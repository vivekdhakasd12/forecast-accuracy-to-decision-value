"""Thesis experiment 1a: the baseline forecasts (week 9 plan, step 2).

Trains the baseline forecasters through the 12 quarterly retraining rounds on
the German data and scores them on Jan 2024 to Oct 2026.

    B1 persistence   yesterday's sun
    B2/B3 ridge      linear model (raw ranges and conformal ranges)
    B4 gbm           LightGBM quantile model (raw and conformal), per seed
    B6 tso           the grid operators' day-ahead forecast (reference only:
                     it is published after the noon gate)

Usage (from the repository root)::

    python thesis/experiments/t1_forecasts.py --models persistence,ridge,tso
    python thesis/experiments/t1_forecasts.py --models gbm --seed 1
    python thesis/experiments/t1_forecasts.py --summarise

Each run writes ``thesis/results/t1_predictions_<tag>.parquet``; ``--summarise``
pools them into ``t1_accuracy.csv`` and ``t1_accuracy_by_era.csv``.
"""
from __future__ import annotations

import argparse
import time
from functools import partial

import numpy as np
import pandas as pd

from riskaware_pv.config import DATA_PROCESSED, ROOT, THESIS_RESULTS, Config
from riskaware_pv.data import features as F
from riskaware_pv.data.smard import load_site_series_smard
from riskaware_pv.evaluation import metrics as M
from riskaware_pv.evaluation import splits as S
from riskaware_pv.evaluation.backtest import run_backtest
from riskaware_pv.models.baselines import RidgeForecaster, SeasonalPersistence
from riskaware_pv.models.gbm import GBMQuantile

DESIGN = DATA_PROCESSED / "design_thesis_de.parquet"


def load_inputs(cfg: Config, force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The raw hourly frame and the leakage-safe design matrix."""
    frame = load_site_series_smard()
    if DESIGN.exists() and not force:
        X = pd.read_parquet(DESIGN)
        X.index = pd.DatetimeIndex(X.index)
    else:
        X = F.build_design_matrix(frame, cfg)
        X.to_parquet(DESIGN)
    return frame, X


def tso_predictions(frame: pd.DataFrame, X: pd.DataFrame, folds) -> pd.DataFrame:
    """The grid operators' forecast, on the same scale and the same test rows."""
    cf = (frame["solar_forecast_tso_mw"] / frame["capacity_mw"]).clip(0.0, 1.2)
    parts = []
    for fold in folds:
        te = fold.slice(X, "test")
        parts.append(pd.DataFrame({
            "y": te["y"].to_numpy(), "point": cf.reindex(te.index).to_numpy(),
            "horizon": te["horizon"].to_numpy(),
            "daylight": te["cos_zenith"].to_numpy() > 1e-3,
            "fold": fold.index, "model": "tso", "variant": "raw"}, index=te.index))
    return pd.concat(parts)


def run(args) -> None:
    cfg = Config.load(ROOT / "configs" / "thesis.yaml")
    frame, X = load_inputs(cfg, force=args.rebuild)
    folds = S.test_folds(cfg)[: args.folds] if args.folds else S.test_folds(cfg)
    wanted = args.models.split(",")
    qs = tuple(cfg.forecast.quantiles)
    n_est = 100 if args.fast else 500
    factories = {}
    if "persistence" in wanted:
        factories["persistence"] = SeasonalPersistence
    if "ridge" in wanted:
        factories["ridge"] = RidgeForecaster
    if "gbm" in wanted:
        factories["gbm"] = partial(GBMQuantile, quantiles=qs,
                                   params=dict(n_estimators=n_est, random_state=args.seed))
    t0 = time.time()
    parts = []
    if factories:
        _, preds = run_backtest(X, factories, cfg, folds=folds, conformalise=True)
        preds["seed"] = args.seed if "gbm" in wanted else 0
        parts.append(preds)
    if "tso" in wanted:
        tso = tso_predictions(frame, X, folds)
        tso["seed"] = 0
        parts.append(tso)
    out = pd.concat(parts)
    THESIS_RESULTS.mkdir(parents=True, exist_ok=True)
    tag = args.tag or ("gbm_seed%d" % args.seed if wanted == ["gbm"] else "_".join(wanted))
    path = THESIS_RESULTS / f"t1_predictions_{tag}.parquet"
    out.to_parquet(path)
    print(f"wrote {path.name}: {len(out)} rows, {time.time() - t0:.0f}s")


def _score(g: pd.DataFrame, quantiles: np.ndarray) -> dict:
    qcols = [f"q{q:.2f}" for q in quantiles]
    has_q = all(c in g for c in qcols) and g[qcols[0]].notna().all()
    qp = g[qcols].to_numpy() if has_q else None
    y, point = g["y"].to_numpy(), g["point"].to_numpy()
    out = M.evaluate_all(y, point, qp, quantiles, float(y.mean() + 1e-9))
    out["n_hours"] = len(g)
    return out


def summarise() -> None:
    cfg = Config.load(ROOT / "configs" / "thesis.yaml")
    quantiles = np.asarray(cfg.forecast.quantiles, dtype=float)
    files = sorted(THESIS_RESULTS.glob("t1_predictions_*.parquet"))
    preds = pd.concat(pd.read_parquet(f) for f in files)
    preds = preds[preds["daylight"]]          # night hours are trivially right
    preds["era"] = S.era(S.delivery_day(pd.DatetimeIndex(preds.index)), cfg)
    keep = ["mae", "rmse", "bias", "crps", "picp90", "pinaw90", "picp50", "n_hours"]

    def table(by: list[str]) -> pd.DataFrame:
        rows = []
        for key, g in preds.groupby(by + ["seed"]):
            rows.append(dict(zip(by + ["seed"], key)) | _score(g, quantiles))
        per_seed = pd.DataFrame(rows)
        cols = [c for c in keep if c in per_seed]
        t = per_seed.groupby(by)[cols].mean()
        t["seeds"] = per_seed.groupby(by)["seed"].nunique()
        t["mae_seed_sd"] = per_seed.groupby(by)["mae"].std().fillna(0.0)
        return t

    acc = table(["model", "variant"]).sort_values("mae")
    ref = acc.loc[("persistence", "raw"), "mae"] if ("persistence", "raw") in acc.index else np.nan
    acc["mae_skill_vs_persistence"] = 1.0 - acc["mae"] / ref
    acc.to_csv(THESIS_RESULTS / "t1_accuracy.csv")
    table(["model", "variant", "era"]).to_csv(THESIS_RESULTS / "t1_accuracy_by_era.csv")
    pd.set_option("display.width", 200)
    print(acc.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="persistence,ridge,tso")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=0, help="only the first N rounds (trial runs)")
    ap.add_argument("--fast", action="store_true", help="smaller LightGBM, for trial runs")
    ap.add_argument("--tag", default="")
    ap.add_argument("--rebuild", action="store_true", help="rebuild the design matrix")
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()
    summarise() if a.summarise else run(a)
