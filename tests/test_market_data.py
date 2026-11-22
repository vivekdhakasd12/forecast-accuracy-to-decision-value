"""Offline tests for the SMARD and reBAP loaders (no network access needed)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riskaware_pv.config import Config
from riskaware_pv.data import features as F
from riskaware_pv.data import imbalance as IMB
from riskaware_pv.data import smard as SM

# The example from the Netztransparenz Web-API documentation (format 9).
REBAP_SAMPLE = """Datum;Zeitzone;von;bis;Datenkategorie;Datentyp;Einheit;reBAP unterdeckt;reBAP ueberdeckt
10.06.2023;UTC;13:00;13:15;reBAP;Qualitätsgesichert;EUR/MWh;103,97;103,97
10.06.2023;UTC;13:15;13:30;reBAP;Qualitätsgesichert;EUR/MWh;104,06;104,06
10.06.2023;UTC;13:30;13:45;reBAP;Qualitätsgesichert;EUR/MWh;104,57;104,57
10.06.2023;UTC;13:45;14:00;reBAP;Qualitätsgesichert;EUR/MWh;-1.234,50;-1.234,50
10.06.2023;UTC;14:00;14:15;reBAP;Qualitätsgesichert;EUR/MWh;50,00;50,00
"""


def test_parse_rebap_csv():
    df = IMB.parse_rebap_csv(REBAP_SAMPLE)
    assert str(df.index.tz) == "UTC"
    assert df.index[0] == pd.Timestamp("2023-06-10 13:00", tz="UTC")
    assert df.index[3] == pd.Timestamp("2023-06-10 13:45", tz="UTC")
    assert df["rebap_short_eur_mwh"].iloc[0] == pytest.approx(103.97)
    assert df["rebap_short_eur_mwh"].iloc[3] == pytest.approx(-1234.50)
    assert (df["rebap_short_eur_mwh"] == df["rebap_long_eur_mwh"]).all()


def test_rebap_hourly_needs_four_quarter_hours(tmp_path, monkeypatch):
    monkeypatch.setattr(IMB, "RAW_DIR", tmp_path)
    monkeypatch.delenv("NTP_CLIENT_ID", raising=False)
    monkeypatch.delenv("NTP_CLIENT_SECRET", raising=False)
    (tmp_path / "sample.csv").write_text(REBAP_SAMPLE, encoding="utf-8")
    hourly = IMB.load_rebap_hourly("2023-06-10 13:00", "2023-06-10 14:00")
    full = hourly.loc[pd.Timestamp("2023-06-10 13:00", tz="UTC")]
    assert full == pytest.approx((103.97 + 104.06 + 104.57 - 1234.50) / 4)
    # 14:00 has one quarter hour only: not a price
    assert np.isnan(hourly.loc[pd.Timestamp("2023-06-10 14:00", tz="UTC")])


def test_rebap_without_data_or_credentials_says_how_to_fix(tmp_path, monkeypatch):
    monkeypatch.setattr(IMB, "RAW_DIR", tmp_path / "empty")
    monkeypatch.delenv("NTP_CLIENT_ID", raising=False)
    monkeypatch.delenv("NTP_CLIENT_SECRET", raising=False)
    with pytest.raises(FileNotFoundError, match="NTP_CLIENT_ID"):
        IMB.load_rebap("2023-01-01", "2023-01-31")


def test_parse_smard_series():
    payload = {"meta_data": {}, "series": [[1688371200000, 10.5], [1688374800000, None],
                                           [1688378400000, -3.0]]}
    s = SM.parse_smard_series(payload)
    assert s.index[0] == pd.Timestamp("2023-07-03 08:00", tz="UTC")
    assert s.iloc[0] == 10.5 and np.isnan(s.iloc[1]) and s.iloc[2] == -3.0


def test_parse_capacity_in_mw():
    payload = {"time": ["01.2019", "02.2019"],
               "production_types": [{"name": "Solar AC", "data": [40.0, 41.0]},
                                    {"name": "Solar DC", "data": [46.242, 46.9]}]}
    cap = SM.parse_capacity(payload)
    assert cap.iloc[0] == pytest.approx(46_242.0)
    assert cap.index[1] == pd.Timestamp("2019-02-01", tz="UTC")


def test_settlement_columns_never_reach_the_features():
    """Imbalance prices and the TSO forecast are published after the gate.

    Poison them completely: the design matrix must not move at all.
    """
    rng = np.random.default_rng(0)
    idx = pd.date_range("2021-01-01", periods=60 * 24, freq="h", tz="UTC")
    hour = idx.hour.to_numpy()
    y = np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None) * rng.beta(4, 2, len(idx))
    frame = pd.DataFrame({
        "target": y, "capacity_mw": 1.0,
        "load_mw": 50_000 + 5_000 * np.sin(hour / 3),
        "price_eur_mwh": 60 + 20 * np.cos(hour / 4),
        "solar_forecast_tso_mw": y * 40_000,
        "imbalance_price_eur_mwh": rng.normal(80, 50, len(idx)),
    }, index=idx)
    cfg = Config()
    X_clean = F.build_design_matrix(frame, cfg)
    poisoned = frame.copy()
    poisoned["solar_forecast_tso_mw"] = 1e9
    poisoned["imbalance_price_eur_mwh"] = -1e9
    X_poison = F.build_design_matrix(poisoned, cfg)
    pd.testing.assert_frame_equal(X_clean, X_poison)


def _drifting_panel(days: int = 3 * 365, seed: int = 1) -> pd.DataFrame:
    """Installed capacity doubles, but feed-in only grows by half: a pure
    bookkeeping drift with no change in weather."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=days * 24, freq="h", tz="UTC")
    hour = idx.hour.to_numpy()
    sun = np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None) * rng.beta(5, 2, len(idx))
    growth = np.linspace(1.0, 2.0, len(idx))
    capacity = 50_000 * growth
    feed_in_share = np.linspace(0.7, 0.5, len(idx))          # more self-consumption
    return pd.DataFrame({"solar_mw": sun * capacity * feed_in_share,
                         "solar_capacity_mw": capacity}, index=idx)


def test_effective_capacity_removes_the_bookkeeping_drift():
    panel = _drifting_panel()
    raw = panel.solar_mw / panel.solar_capacity_mw
    eff = panel.solar_mw / SM.effective_capacity(panel)
    yr = panel.index.year
    raw_peaks = raw.groupby(yr).quantile(0.995)
    eff_peaks = eff.groupby(yr).quantile(0.995)
    assert raw_peaks.iloc[-1] < 0.8 * raw_peaks.iloc[0]      # the raw measure sinks
    assert abs(eff_peaks.iloc[-1] - eff_peaks.iloc[1]) < 0.06  # the new one does not


def test_effective_capacity_only_uses_the_past():
    panel = _drifting_panel()
    cut = pd.Timestamp("2022-07-01", tz="UTC")
    clean = SM.effective_capacity(panel)
    poisoned = panel.copy()
    poisoned.loc[poisoned.index >= cut, "solar_mw"] *= 10.0
    dirty = SM.effective_capacity(poisoned)
    before = clean.index < cut
    assert np.allclose(clean[before], dirty[before])
    # and the poison does show up later, so the test is not vacuous
    assert not np.allclose(clean[~before], dirty[~before])


# ---- caching edge cases (code review data-5, data-6, data-7) ----------------
def _rebap_month_csv(month: str, drop_last: int = 0) -> str:
    start = pd.Timestamp(month)
    qh = pd.date_range(start, start + pd.offsets.MonthBegin(1), freq="15min",
                       inclusive="left")
    qh = qh[:len(qh) - drop_last] if drop_last else qh
    head = "Datum;Zeitzone;von;bis;Datenkategorie;Datentyp;Einheit;reBAP unterdeckt;reBAP ueberdeckt\n"
    rows = [f"{t:%d.%m.%Y};UTC;{t:%H:%M};{t + pd.Timedelta(minutes=15):%H:%M};reBAP;"
            f"Qualitätsgesichert;EUR/MWh;50,00;50,00" for t in qh]
    return head + "\n".join(rows) + "\n"


def test_partial_month_is_fetched_again_until_complete(tmp_path, monkeypatch):
    monkeypatch.setattr(IMB, "RAW_DIR", tmp_path)
    (tmp_path / "rebap_2026-09.csv").write_text(_rebap_month_csv("2026-09-01"))
    (tmp_path / "rebap_2026-10.csv").write_text(_rebap_month_csv("2026-10-01", drop_last=100))
    assert IMB.month_is_complete(tmp_path / "rebap_2026-09.csv", pd.Timestamp("2026-09-01"))
    assert not IMB.month_is_complete(tmp_path / "rebap_2026-10.csv", pd.Timestamp("2026-10-01"))

    fetched = []

    class _Resp:
        def __init__(self, url): self.url = url
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self):
            fetched.append(self.url)
            return _rebap_month_csv("2026-10-01").encode()

    monkeypatch.setenv("NTP_CLIENT_ID", "x")
    monkeypatch.setenv("NTP_CLIENT_SECRET", "y")
    monkeypatch.setattr(IMB, "_token", lambda *a: "token")
    monkeypatch.setattr(IMB.urllib.request, "urlopen", lambda req, timeout=0: _Resp(req.full_url))
    IMB.download_rebap("2026-09-01", "2026-10-31 23:00")
    assert len(fetched) == 1 and "2026-10-01" in fetched[0]       # September skipped
    assert IMB.month_is_complete(tmp_path / "rebap_2026-10.csv", pd.Timestamp("2026-10-01"))


def test_empty_rebap_file_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(IMB, "RAW_DIR", tmp_path)
    monkeypatch.delenv("NTP_CLIENT_ID", raising=False)
    monkeypatch.delenv("NTP_CLIENT_SECRET", raising=False)
    (tmp_path / "rebap_2023-06.csv").write_text(REBAP_SAMPLE, encoding="utf-8")
    (tmp_path / "rebap_2023-07.csv").write_text("")
    out = IMB.load_rebap("2023-06-10", "2023-06-10 14:00")
    assert len(out) == 5


def test_only_short_gaps_are_filled():
    from riskaware_pv.data.opsd import _fill_short_gaps
    s = pd.Series(np.arange(30, dtype=float))
    s[3:5] = np.nan          # 2-hour gap  -> filled
    s[10:20] = np.nan        # 10-hour gap -> untouched, including its first hours
    out = _fill_short_gaps(s, max_gap=3)
    assert out[3:5].tolist() == [3.0, 4.0]
    assert out[10:20].isna().all()


def test_autumn_clock_change_week_is_not_cut_short():
    # SMARD week starting Mon 2023-10-23 00:00 German time lasts 169 hours.
    w1 = int(pd.Timestamp("2023-10-22 22:00", tz="UTC").value // 10**6)
    w2 = int(pd.Timestamp("2023-10-29 23:00", tz="UTC").value // 10**6)
    t0 = int(pd.Timestamp("2023-10-29 22:00", tz="UTC").value // 10**6)   # its last hour
    weeks = SM.select_weeks([w1, w2], t0, t0)
    assert [s for s, _ in weeks] == [w1]


def test_smard_index_falls_back_to_cache_offline(tmp_path, monkeypatch):
    monkeypatch.setattr(SM, "RAW_DIR", tmp_path)
    monkeypatch.setattr(SM, "_get_json", lambda url: {"timestamps": [1, 2, 3]})
    assert SM._index(4068, "DE", "hour")["timestamps"] == [1, 2, 3]

    def offline(url):
        raise RuntimeError("no network")
    monkeypatch.setattr(SM, "_get_json", offline)
    assert SM._index(4068, "DE", "hour")["timestamps"] == [1, 2, 3]
