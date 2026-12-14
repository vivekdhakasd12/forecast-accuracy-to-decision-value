"""Thesis year split and quarterly retraining schedule (Week 9 plan, sec. 2).

The unit of every block is the German delivery day, never the UTC hour, so a
23- or 25-hour clock-change day is never cut in half::

    2019 ......... 2022 | 2023 H1 | 2023 H2 | 2024 ............ Oct 2026
    [---- train ------][-- tune -][- calib -][------ test (quarterly refits) --]

Two kinds of fold come out of here:

* :func:`tuning_fold` -- train 2019-2022, score on Jan-Jun 2023.  Used only to
  choose settings; nothing from it is reported.
* :func:`test_folds` -- one per quarter of the test period.  The refit before
  quarter ``k`` uses every delivery day before it: the newest
  ``calib_months`` calibrate (conformal, measured penalties), everything older
  trains.  The ``embargo_days`` right before the quarter are dropped, because
  at the noon gate on day D-1 the realised output of day D-1 is not yet known.

Both kinds have ``index``, ``train``, ``calib``, ``test`` and ``slice(X,
part)``, so they drop straight into :func:`evaluation.backtest.run_backtest`.
Ranges are half-open ``[lo, hi)`` on tz-naive local midnights.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Config

Range = tuple[pd.Timestamp, pd.Timestamp]


def delivery_day(index: pd.DatetimeIndex, timezone: str = "Europe/Berlin") -> pd.DatetimeIndex:
    """German calendar day each hourly row is delivered on (tz-naive midnight)."""
    if index.tz is None:
        return index.normalize()
    return index.tz_convert(timezone).tz_localize(None).normalize()


@dataclass(frozen=True)
class DayFold:
    index: int
    train: Range
    calib: Range
    test: Range
    timezone: str = "Europe/Berlin"
    kind: str = "test"            # "tune" | "test"

    def days(self, part: str) -> pd.DatetimeIndex:
        lo, hi = getattr(self, part)
        return pd.date_range(lo, hi, freq="D", inclusive="left")

    def mask(self, X: pd.DataFrame, part: str) -> np.ndarray:
        lo, hi = getattr(self, part)
        day = delivery_day(X.index, self.timezone)
        return np.asarray((day >= lo) & (day < hi))

    def slice(self, X: pd.DataFrame, part: str) -> pd.DataFrame:
        return X.loc[self.mask(X, part)]

    def __str__(self) -> str:  # pragma: no cover - logging only
        last = lambda r: (r[1] - pd.Timedelta(days=1)).date()
        return (f"{self.kind}{self.index}: train {self.train[0].date()}->{last(self.train)} | "
                f"cal {self.calib[0].date()}->{last(self.calib)} | "
                f"test {self.test[0].date()}->{last(self.test)}")


def _d(s: str) -> pd.Timestamp:
    return pd.Timestamp(s).normalize()


def tuning_fold(cfg: Config) -> DayFold:
    sp, tz = cfg.split, cfg.forecast.timezone
    start, tune, calib = _d(sp.start), _d(sp.tune_start), _d(sp.calib_start)
    cut = tune - pd.Timedelta(days=sp.embargo_days)
    return DayFold(index=0, train=(start, cut), calib=(cut, cut),
                   test=(tune, calib), timezone=tz, kind="tune")


def refit_dates(cfg: Config) -> list[pd.Timestamp]:
    """First delivery day of each test quarter."""
    sp = cfg.split
    end_excl = _d(sp.end) + pd.Timedelta(days=1)
    dates = pd.date_range(_d(sp.test_start), end_excl, freq=f"{sp.refit_months}MS",
                          inclusive="left")
    return list(dates)


def test_folds(cfg: Config) -> list[DayFold]:
    sp, tz = cfg.split, cfg.forecast.timezone
    start = _d(sp.start)
    end_excl = _d(sp.end) + pd.Timedelta(days=1)
    starts = refit_dates(cfg)
    folds = []
    for i, t0 in enumerate(starts):
        t1 = starts[i + 1] if i + 1 < len(starts) else end_excl
        cal_lo = t0 - pd.DateOffset(months=sp.calib_months)
        cal_hi = t0 - pd.Timedelta(days=sp.embargo_days)
        folds.append(DayFold(index=i, train=(start, cal_lo), calib=(cal_lo, cal_hi),
                             test=(t0, t1), timezone=tz, kind="test"))
    return folds


def era(days: pd.DatetimeIndex | pd.Series, cfg: Config) -> np.ndarray:
    """'hourly' before the 15-minute day-ahead switch, 'quarter_hour' from it."""
    days = pd.DatetimeIndex(days)
    return np.where(days < _d(cfg.split.era_break), "hourly", "quarter_hour")


def schedule_table(cfg: Config) -> pd.DataFrame:
    """One row per fold: block bounds (inclusive last day) and day counts."""
    rows = []
    for f in [tuning_fold(cfg), *test_folds(cfg)]:
        row = {"fold": f"{f.kind}{f.index}"}
        for part in ("train", "calib", "test"):
            lo, hi = getattr(f, part)
            n = (hi - lo).days
            row[f"{part}_first"] = lo.date() if n else None
            row[f"{part}_last"] = (hi - pd.Timedelta(days=1)).date() if n else None
            row[f"{part}_days"] = n
        rows.append(row)
    return pd.DataFrame(rows)
