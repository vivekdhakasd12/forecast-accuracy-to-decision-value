"""German generation, load and day-ahead price from SMARD (Bundesnetzagentur).

Why this exists: the OPSD package that Case Study 1 used stops on 2020-09-30,
and the German day-ahead price in it only starts at the 2018 bidding-zone split.
The thesis needs real prices over a longer, more recent window, so this module
rebuilds the German panel from SMARD, which is free, needs no account, and is
published under CC BY 4.0.

    https://www.smard.de  (Bundesnetzagentur | SMARD.de)

Series used (SMARD "filter" ids):

======  ======  ===============================================  =========================
filter  region  meaning                                          column
======  ======  ===============================================  =========================
4068    DE      PV generation, realised                          ``solar_mw``
125     DE      PV generation, TSO day-ahead forecast            ``solar_forecast_tso_mw``
410     DE      total load (Netzlast)                            ``load_mw``
4169    DE-LU   day-ahead price, DE-LU bidding zone              ``price_eur_mwh``
======  ======  ===============================================  =========================

Installed PV capacity (for the capacity-factor target) comes from the
Energy-Charts API of Fraunhofer ISE, monthly, in GW (DC nameplate), which is the
same convention as the OPSD capacity column used in Case Study 1.

Two columns are *not* allowed to become features, and ``features.py`` never
reads them: ``solar_forecast_tso_mw`` (published after the 12:00 gate, so it
is only fair as a benchmark), and the imbalance price (settled long after
delivery).  They ride along in the panel so that evaluation can use them.

Every downloaded file is cached under ``data/raw/smard`` and
``data/raw/energy_charts``, so a rebuild never hits the network twice.
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATA_INTERIM, DATA_RAW
from .opsd import _longest_valid_span, _quality_control

SMARD_BASE = "https://www.smard.de/app/chart_data"
ENERGY_CHARTS_CAPACITY = (
    "https://api.energy-charts.info/installed_power"
    "?country=de&time_step=monthly&installation_decommission=false"
)

SMARD_SERIES: dict[str, tuple[int, str]] = {
    "solar_mw": (4068, "DE"),
    "solar_forecast_tso_mw": (125, "DE"),
    "load_mw": (410, "DE"),
    "price_eur_mwh": (4169, "DE-LU"),
}

# Default study window.  It starts after the 2018 DE-LU split (one price
# definition throughout) and runs to the end of October 2026.
#
# Note on 2025-10-01: from that day the day-ahead market trades 15-minute
# products.  SMARD's hourly price after that date is the average of the four
# quarter-hour prices.  The thesis keeps an hourly schedule for the whole window
# and states this as an approximation; ``AUCTION_15MIN_FROM`` marks the switch
# so results can be reported separately for the two periods.
DEFAULT_START = "2019-01-01"
DEFAULT_END = "2026-10-31 23:00"
AUCTION_15MIN_FROM = "2025-10-01"

RAW_DIR = DATA_RAW / "smard"
CAPACITY_JSON = DATA_RAW / "energy_charts" / "installed_power_de_monthly.json"
PANEL_PARQUET = DATA_INTERIM / "smard_de_panel.parquet"

_WEEK_MS = 7 * 24 * 3600 * 1000


# --------------------------------------------------------------------------- #
# low-level fetching
# --------------------------------------------------------------------------- #
def _get_json(url: str, retries: int = 3) -> dict:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "riskaware-pv"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # network hiccup: back off and retry
            last = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"could not fetch {url}: {last}")


def _cached_json(url: str, path: Path, refresh: bool = False) -> dict:
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    data = _get_json(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return data


def parse_smard_series(payload: dict) -> pd.Series:
    """Turn one SMARD chart-data file into a UTC-indexed float series.

    SMARD stores ``[epoch_ms, value]`` pairs, where the timestamp is the
    *start* of the interval and missing values are ``null``.
    """
    pairs = payload.get("series") or []
    if not pairs:
        return pd.Series(dtype=float)
    ts, vals = zip(*pairs)
    idx = pd.to_datetime(np.asarray(ts, dtype="int64"), unit="ms", utc=True)
    return pd.Series(np.asarray([np.nan if v is None else v for v in vals], dtype=float),
                     index=idx)


def select_weeks(stamps: list[int], t0_ms: int, t1_ms: int) -> list[tuple[int, int]]:
    """Weekly files that overlap [t0, t1], each with its end (epoch ms).

    A SMARD week starts on Monday 00:00 German time, so it lasts 167, 168 or
    169 hours.  Each week's end is therefore taken from the *next* file's start,
    not from a fixed 168 hours, which would miss the last hour of the autumn
    clock-change week.  The newest file has no successor; it gets 169 hours.
    """
    stamps = sorted(stamps)
    out = []
    for i, s in enumerate(stamps):
        end = stamps[i + 1] if i + 1 < len(stamps) else s + _WEEK_MS + 3_600_000
        if s <= t1_ms and end > t0_ms:
            out.append((s, end))
    return out


def _index(filter_id: int, region: str, resolution: str) -> dict:
    """The list of weekly files; cached so a rebuild works offline."""
    path = RAW_DIR / f"index_{filter_id}_{region}_{resolution}.json"
    try:
        data = _get_json(f"{SMARD_BASE}/{filter_id}/{region}/index_{resolution}.json")
    except RuntimeError:
        if path.exists():
            return json.loads(path.read_text())
        raise
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return data


def fetch_smard_series(filter_id: int, region: str, start: str, end: str,
                       resolution: str = "hour", refresh: bool = False) -> pd.Series:
    """Download (or reuse) every weekly SMARD file that overlaps [start, end]."""
    t0 = pd.Timestamp(start, tz="UTC")
    t1 = pd.Timestamp(end, tz="UTC")
    index = _index(filter_id, region, resolution)
    now_ms = pd.Timestamp.now(tz="UTC").value // 10**6
    parts = []
    for s, week_end in select_weeks(index["timestamps"], t0.value // 10**6, t1.value // 10**6):
        name = f"{filter_id}_{region}_{resolution}_{s}.json"
        url = f"{SMARD_BASE}/{filter_id}/{region}/{name}"
        # A week that is not over yet will still change: never cache it.
        complete = week_end < now_ms - 2 * 86_400_000
        payload = (_cached_json(url, RAW_DIR / name, refresh=refresh) if complete
                   else _get_json(url))
        parts.append(parse_smard_series(payload))
    if not parts:
        return pd.Series(dtype=float)
    out = pd.concat(parts).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out.loc[t0:t1]


def parse_capacity(payload: dict, name: str = "Solar DC") -> pd.Series:
    """Monthly installed capacity in MW, indexed by the first hour of each month (UTC)."""
    months = pd.to_datetime(payload["time"], format="%m.%Y")
    for item in payload["production_types"]:
        if item["name"] == name:
            gw = np.asarray([np.nan if v is None else v for v in item["data"]], dtype=float)
            return pd.Series(gw * 1000.0, index=months.tz_localize("UTC"), name="capacity_mw")
    raise KeyError(f"{name!r} not in Energy-Charts payload")


def fetch_solar_capacity(refresh: bool = False) -> pd.Series:
    return parse_capacity(_cached_json(ENERGY_CHARTS_CAPACITY, CAPACITY_JSON, refresh=refresh))


# --------------------------------------------------------------------------- #
# panel
# --------------------------------------------------------------------------- #
def build_de_panel(start: str = DEFAULT_START, end: str = DEFAULT_END,
                   force: bool = False, refresh: bool = False,
                   with_imbalance: bool = True) -> pd.DataFrame:
    """Hourly German panel on a gap-free UTC clock, cached as parquet."""
    if PANEL_PARQUET.exists() and not force and not refresh:
        cached = pd.read_parquet(PANEL_PARQUET)
        covers = (cached.index.min() <= pd.Timestamp(start, tz="UTC")
                  and cached.index.max() >= pd.Timestamp(end, tz="UTC"))
        # A panel built before the reBAP files existed has an empty imbalance
        # column; rebuild it once they are there instead of serving it forever.
        from .imbalance import RAW_DIR as REBAP_DIR
        stale = (with_imbalance and REBAP_DIR.exists() and any(REBAP_DIR.glob("*.csv"))
                 and cached.get("imbalance_price_eur_mwh", pd.Series(dtype=float)).isna().all())
        if covers and not stale:
            return cached.loc[pd.Timestamp(start, tz="UTC"):pd.Timestamp(end, tz="UTC")]

    cols = {}
    for col, (fid, region) in SMARD_SERIES.items():
        cols[col] = fetch_smard_series(fid, region, start, end, refresh=refresh)
    full = pd.date_range(pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"),
                         freq="h", name="utc_timestamp")
    df = pd.DataFrame({c: s.reindex(full) for c, s in cols.items()}, index=full)

    cap = fetch_solar_capacity(refresh=refresh)
    df["solar_capacity_mw"] = cap.reindex(full, method="ffill")

    if with_imbalance:
        from .imbalance import load_rebap_hourly  # local import: optional source
        try:
            df["imbalance_price_eur_mwh"] = load_rebap_hourly(start, end).reindex(full)
        except FileNotFoundError:
            df["imbalance_price_eur_mwh"] = np.nan

    # Fill only gaps of up to three hours.  (Hours with a price of exactly zero
    # are real market outcomes, not gaps, and are left as they are.)
    df = _quality_control(df, strict_gaps=True)
    PANEL_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PANEL_PARQUET)
    return df


def effective_capacity(panel: pd.DataFrame, window_days: int = 365,
                       quantile: float = 0.995, min_days: int = 180) -> pd.Series:
    """Installed capacity rescaled to what actually reaches the grid data.

    Dividing SMARD feed-in by installed DC capacity drifts downward over the
    years: a sunny summer noon reads 0.46 of capacity in 2019 and 0.34 in 2025.
    The sun did not change; more of the new capacity is rooftop PV whose output
    is used on site and never appears as feed-in, and more plants curtail at
    negative prices.  A model would read that bookkeeping drift as weather.

    The fix keeps the monthly installed capacity, which tracks fleet growth,
    and multiplies it by how high the output actually reached relative to it
    (the ``quantile`` of hourly feed-in / capacity) over the ``window_days``
    *before* each month starts.  Only the past is used, so the scale is known
    at every gate.  The first months, which have less than ``min_days`` of
    history, reuse the first value that can be computed; they fall in the
    training years only.
    """
    cf = (panel["solar_mw"] / panel["solar_capacity_mw"]).dropna()
    months = pd.date_range(panel.index.min().normalize(), panel.index.max(),
                           freq="MS", tz="UTC")
    factor = {}
    for m in months:
        past = cf.loc[m - pd.Timedelta(days=window_days): m - pd.Timedelta(hours=1)]
        if past.index.normalize().nunique() >= min_days:
            factor[m] = float(past.quantile(quantile))
    if not factor:
        raise ValueError("not enough history to estimate the effective capacity")
    f = pd.Series(factor).reindex(months).bfill()
    hourly = f.reindex(panel.index, method="ffill").bfill()
    return (panel["solar_capacity_mw"] * hourly).rename("effective_capacity_mw")


def load_site_series_smard(target: str = "solar", start: str = DEFAULT_START,
                           end: str = DEFAULT_END, force: bool = False,
                           normalise: str = "effective") -> pd.DataFrame:
    """Same contract as :func:`opsd.load_site_series`, built from SMARD.

    The target is a capacity factor.  ``normalise="effective"`` (default)
    divides by :func:`effective_capacity`, which removes the downward drift of
    feed-in relative to installed capacity.  ``normalise="capacity"`` divides
    by installed DC capacity as Case Study 1 did with OPSD.
    """
    if target != "solar":
        raise KeyError("the SMARD panel is built for the solar target only")
    panel = build_de_panel(start, end, force=force)
    if normalise == "effective":
        cap = effective_capacity(panel)
    elif normalise == "capacity":
        cap = panel["solar_capacity_mw"]
    else:
        raise ValueError(f"unknown normalisation {normalise!r}")
    out = pd.DataFrame(index=panel.index)
    out["target_mw"] = panel["solar_mw"]
    out["capacity_mw"] = cap
    out["target"] = (panel["solar_mw"] / cap).clip(0.0, 1.2)
    for extra in ("load_mw", "price_eur_mwh", "solar_mw", "solar_forecast_tso_mw",
                  "imbalance_price_eur_mwh"):
        if extra in panel:
            out[extra] = panel[extra]
    out.attrs["normalisation"] = normalise
    out.attrs["country"] = "DE"
    out.attrs["source"] = "smard"
    s, e = _longest_valid_span(out["target"])
    return out.loc[s:e]


if __name__ == "__main__":  # pragma: no cover - manual build
    import argparse

    ap = argparse.ArgumentParser(description="Build the SMARD German panel")
    ap.add_argument("--start", default=DEFAULT_START)
    ap.add_argument("--end", default=DEFAULT_END)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    p = build_de_panel(a.start, a.end, force=a.force)
    print(p.describe().T.to_string())
    print(p.index.min(), "->", p.index.max(), len(p), "hours")
    print("missing share per column:\n", p.isna().mean().round(4).to_string())
