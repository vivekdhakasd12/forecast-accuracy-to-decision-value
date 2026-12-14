"""The thesis year split and quarterly retraining (Week 9 plan, step 1).

The one rule: no delivery day that is scored may reach the model or its
calibration, and nothing that is still being delivered at the noon gate may
either.  Every check works on German delivery days, so clock-change days stay
whole.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riskaware_pv.config import ROOT, Config
from riskaware_pv.evaluation import splits as S

TZ = "Europe/Berlin"


@pytest.fixture(scope="module")
def cfg() -> Config:
    return Config.load(ROOT / "configs" / "thesis.yaml")


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    """Hourly UTC frame over the whole thesis sample; y is the day number."""
    idx = pd.date_range("2018-12-31 23:00", "2026-10-31 22:00", freq="h", tz="UTC")
    day = S.delivery_day(idx, TZ)
    return pd.DataFrame({"y": (day - day.min()).days.astype(float)}, index=idx)


def test_thesis_yaml_carries_the_split(cfg):
    assert cfg.split.test_start == "2024-01-01"
    assert cfg.split.refit_months == 3 and cfg.split.calib_months == 6
    assert cfg.forecast.timezone == TZ


def test_tuning_fold_is_2019_to_2022_then_first_half_of_2023(cfg):
    f = S.tuning_fold(cfg)
    assert f.train[0] == pd.Timestamp("2019-01-01")
    assert f.train[1] == pd.Timestamp("2022-12-31")       # embargo drops 31 Dec
    assert f.test == (pd.Timestamp("2023-01-01"), pd.Timestamp("2023-07-01"))
    assert f.test[1] <= pd.Timestamp(cfg.split.test_start)


def test_twelve_quarterly_refits(cfg):
    folds = S.test_folds(cfg)
    assert len(folds) == 12
    assert folds[0].test[0] == pd.Timestamp("2024-01-01")
    assert folds[-1].test == (pd.Timestamp("2026-10-01"), pd.Timestamp("2026-11-01"))
    # first refit calibrates on Jul-Dec 2023 (minus the embargo day)
    assert folds[0].calib == (pd.Timestamp("2023-07-01"), pd.Timestamp("2023-12-31"))


def test_every_test_day_is_scored_exactly_once(cfg):
    days = np.concatenate([f.days("test") for f in S.test_folds(cfg)])
    want = pd.date_range("2024-01-01", "2026-10-31", freq="D")
    assert len(days) == len(want) == 1035
    assert (pd.DatetimeIndex(days) == want).all()


def test_blocks_are_ordered_and_embargoed(cfg):
    emb = pd.Timedelta(days=cfg.split.embargo_days)
    for f in [S.tuning_fold(cfg), *S.test_folds(cfg)]:
        assert f.train[0] < f.train[1] <= f.calib[0] <= f.calib[1]
        assert f.calib[1] + emb == f.test[0]
        assert f.test[0] < f.test[1]


def test_no_scored_or_undelivered_day_reaches_training(cfg, frame):
    for f in [S.tuning_fold(cfg), *S.test_folds(cfg)]:
        seen = pd.concat([f.slice(frame, "train"), f.slice(frame, "calib")])
        test = f.slice(frame, "test")
        assert seen.index.intersection(test.index).empty
        last_seen = S.delivery_day(seen.index, TZ).max()
        gate_day = f.test[0] - pd.Timedelta(days=1)   # gate for day 1 of the test is here
        assert last_seen < gate_day, f"{f}: day {last_seen.date()} not observed at the gate"


def test_poisoning_the_future_leaves_the_fit_data_unchanged(cfg, frame):
    for f in S.test_folds(cfg):
        cut = f.test[0] - pd.Timedelta(days=cfg.split.embargo_days)
        poisoned = frame.copy()
        poisoned.loc[S.delivery_day(frame.index, TZ) >= cut, "y"] = np.nan
        for part in ("train", "calib"):
            pd.testing.assert_frame_equal(f.slice(frame, part), f.slice(poisoned, part))


def test_clock_change_days_stay_whole(cfg, frame):
    day = S.delivery_day(frame.index, TZ)
    folds = S.test_folds(cfg)
    for d, hours in [("2024-03-31", 23), ("2024-10-27", 25), ("2026-10-25", 25)]:
        rows = frame.index[day == pd.Timestamp(d)]
        assert len(rows) == hours
        owners = [f.index for f in folds if f.mask(frame.loc[rows], "test").all()]
        assert len(owners) == 1


def test_first_hour_after_german_midnight_belongs_to_the_new_quarter(cfg, frame):
    # 2024-03-31 22:00 UTC is 00:00 CEST on 1 April: the first hour of Q2
    ts = pd.DatetimeIndex([pd.Timestamp("2024-03-31 22:00", tz="UTC")])
    assert S.delivery_day(ts, TZ)[0] == pd.Timestamp("2024-04-01")
    q2 = S.test_folds(cfg)[1]
    assert q2.mask(frame.loc[ts], "test").all()


def test_era_split_at_the_15_minute_switch(cfg):
    labels = S.era(pd.DatetimeIndex(["2025-09-30", "2025-10-01"]), cfg)
    assert list(labels) == ["hourly", "quarter_hour"]


def test_real_panel_covers_the_whole_split(cfg):
    path = ROOT / "data" / "interim" / "smard_de_panel.parquet"
    if not path.exists():
        pytest.skip("SMARD panel not downloaded")
    idx = pd.read_parquet(path, columns=["solar_mw"]).index
    day = S.delivery_day(idx, TZ)
    assert day.min() <= pd.Timestamp(cfg.split.start)
    assert day.max() >= pd.Timestamp(cfg.split.end)
