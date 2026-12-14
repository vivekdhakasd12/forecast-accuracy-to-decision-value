"""Thesis experiment 1b: from baseline forecasts to euros (week 9 plan, step 3).

For every test day each baseline makes its promise at the noon gate and the
day is then settled.  The decision maker is a 2 MW solar generator with no own
load, with or without a 4 MWh battery.

Promise rules
    oracle        knows tomorrow's sun (lower bound, defines regret)
    *_point       promise = the forecast
    *_tau         promise = the forecast range read at the cost-optimal level
                  for each hour (the "smart shortcut")
    ridge_stoch   40 scenarios from the ridge range, optimiser weighs them
    tso_point     the grid operators' forecast (reference: published after the gate)

Price settings
    real      promise with today's day-ahead prices + penalties measured on
              past data; settle with the real day-ahead price and real reBAP
    lopsided  stylised: short costs DA + 60, long earns DA - 15 (EUR/MWh);
              promise with today's prices, settle with tomorrow's

Usage (from the repository root)::

    python thesis/experiments/t2_dispatch.py --battery none --prices real
    python thesis/experiments/t2_dispatch.py --summarise
"""
from __future__ import annotations

import argparse
import copy
import time

import numpy as np
import pandas as pd

from riskaware_pv.config import DATA_INTERIM, ROOT, THESIS_RESULTS, Config
from riskaware_pv.decision import dispatch as D
from riskaware_pv.decision import market as MK
from riskaware_pv.decision import policies as P
from riskaware_pv.evaluation import splits as S

LOPSIDED = (60.0, 15.0)            # (penalty short, penalty long), EUR/MWh
BATTERIES = {"none": 0.0, "4mwh": 4.0}


def site_config(cfg: Config, battery: str) -> Config:
    """A pure generator: no own load; battery as requested."""
    c = copy.deepcopy(cfg)
    if battery == "none":
        b = c.battery
        b.energy_mwh, b.power_mw = 1e-6, 0.0
        b.soc_min, b.soc_max, b.soc_init = 0.0, 1.0, 0.0
    return c


def load_predictions() -> dict[tuple[str, str, int], pd.DataFrame]:
    files = sorted(THESIS_RESULTS.glob("t1_predictions_*.parquet"))
    preds = pd.concat(pd.read_parquet(f) for f in files)
    return {k: g.sort_index() for k, g in preds.groupby(["model", "variant", "seed"])}


def commit_and_settle(scenarios_mw: np.ndarray, actual_mw: np.ndarray, cfg: Config,
                      gate: D.DayPrices, settle: D.DayPrices) -> dict:
    T = len(actual_mw)
    hours, load = np.arange(T), np.zeros(T)
    bat, mkt = cfg.battery, cfg.market
    res = D.solve_commitment(np.atleast_2d(scenarios_mw), load, hours, bat, mkt,
                             terminal_soc=bat.soc_init, prices=gate)
    if not res.feasible:
        raise RuntimeError(f"commitment LP not solved: {res.status}")
    out = D.evaluate_commitment(res.schedule, actual_mw, load, hours, bat, mkt,
                                terminal_soc=bat.soc_init, prices=gate, settle_prices=settle)
    if out["status"] != "optimal":
        raise RuntimeError("settlement LP not solved")
    return {"total_cost": out["total_cost"], "day_ahead_cost": out["day_ahead_cost"],
            "imbalance_cost": out["imbalance_cost"], "short_mwh": out["energy_short_mwh"],
            "long_mwh": out["energy_long_mwh"], "curtailed_mwh": out["curtailed_mwh"],
            "promised_mwh": float(-res.schedule.sum())}


def run(args) -> None:
    cfg = site_config(Config.load(ROOT / "configs" / "thesis.yaml"), args.battery)
    nameplate = cfg.battery.pv_nameplate_mw
    quantiles = np.asarray(cfg.forecast.quantiles, dtype=float)
    qcols = [f"q{q:.2f}" for q in quantiles]
    panel = pd.read_parquet(DATA_INTERIM / "smard_de_panel.parquet")
    preds = load_predictions()
    ref = preds[("ridge", "raw", 0)]
    day_of = S.delivery_day(pd.DatetimeIndex(ref.index))
    gbm_seeds = sorted(s for (m, v, s) in preds if m == "gbm" and v == "cqr")

    rows, t0 = [], time.time()
    for fold in S.test_folds(cfg):
        pen = MK.calibrate_penalties(
            panel, (fold.test[0] - pd.Timedelta(days=cfg.split.embargo_days))
            .tz_localize("Europe/Berlin"))
        days = fold.days("test")[: args.days] if args.days else fold.days("test")
        for day in days:
            idx = ref.index[day_of == day]
            if len(idx) == 0:
                continue
            local_hour = idx.tz_convert("Europe/Berlin").hour.to_numpy()
            if args.prices == "real":
                gate = MK.gate_prices(panel, idx, pen)
                settle = MK.settlement_prices(panel, idx)
                ps, pl = pen.at(local_hour)
                tau = pl / (ps + pl)
            else:
                ps, pl = LOPSIDED
                gate = D.DayPrices.dual_price(MK.gate_day_ahead_estimate(panel, idx), ps, pl)
                settle = D.DayPrices.dual_price(panel["price_eur_mwh"].reindex(idx).to_numpy(),
                                                ps, pl)
                tau = np.full(len(idx), pl / (ps + pl))

            actual = ref.loc[idx, "y"].to_numpy() * nameplate

            def point(key):
                return preds[key].loc[idx, "point"].to_numpy() * nameplate

            def at_tau(key):
                q = np.sort(preds[key].loc[idx, qcols].to_numpy(), axis=1)
                return np.array([np.interp(tau[t], quantiles, q[t])
                                 for t in range(len(idx))]) * nameplate

            plans: list[tuple[str, int, np.ndarray]] = [
                ("oracle", 0, actual),
                ("persistence_point", 0, point(("persistence", "raw", 0))),
                ("ridge_point", 0, point(("ridge", "raw", 0))),
                ("ridge_tau", 0, at_tau(("ridge", "cqr", 0))),
                ("tso_point", 0, point(("tso", "raw", 0))),
            ]
            for s in gbm_seeds:
                plans.append(("gbm_point", s, point(("gbm", "cqr", s))))
                plans.append(("gbm_tau", s, at_tau(("gbm", "cqr", s))))
            # same random scenarios for a given day, whatever else is run
            rng = np.random.default_rng([cfg.seed, int(day.strftime("%Y%m%d"))])
            scen = P.scenarios_from_quantiles(
                preds[("ridge", "cqr", 0)].loc[idx, qcols].to_numpy(), quantiles,
                cfg.market.n_scenarios, rng=rng) * nameplate
            plans.append(("ridge_stoch", 0, scen))

            for name, seed, scenario in plans:
                r = commit_and_settle(scenario, actual, cfg, gate, settle)
                rows.append({"date": day.date(), "fold": fold.index, "policy": name,
                             "seed": seed, "hours": len(idx), **r})
        print(f"  {fold.kind}{fold.index} done, {time.time() - t0:.0f}s", flush=True)

    daily = pd.DataFrame(rows)
    oracle = daily[daily.policy == "oracle"].set_index("date")["total_cost"]
    daily["regret"] = daily["total_cost"] - daily["date"].map(oracle)
    THESIS_RESULTS.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{args.battery}_{args.prices}"
    daily.to_csv(THESIS_RESULTS / f"t2_daily_{tag}.csv", index=False)
    print(f"wrote t2_daily_{tag}.csv: {daily.date.nunique()} days, {len(daily)} rows")


def summarise() -> None:
    out = []
    for f in sorted(THESIS_RESULTS.glob("t2_daily_*.csv")):
        battery, prices = f.stem.replace("t2_daily_", "").split("_", 1)
        d = pd.read_csv(f)
        # average the LightGBM seeds per day first, then over days
        per_day = d.groupby(["policy", "date"])[
            ["total_cost", "regret", "short_mwh", "long_mwh", "curtailed_mwh"]].mean()
        t = per_day.groupby("policy").mean()
        t["days"] = per_day.groupby("policy").size()
        base = t.loc["persistence_point", "regret"]
        t["gap_closed_vs_persistence"] = 1.0 - t["regret"] / base
        t.insert(0, "prices", prices)
        t.insert(0, "battery", battery)
        out.append(t.reset_index())
    table = pd.concat(out).sort_values(["prices", "battery", "regret"])
    table.to_csv(THESIS_RESULTS / "t2_money.csv", index=False)
    pd.set_option("display.width", 220)
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--battery", choices=list(BATTERIES), default="none")
    ap.add_argument("--prices", choices=["real", "lopsided"], default="real")
    ap.add_argument("--days", type=int, default=0, help="first N days of each round (trial)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()
    summarise() if a.summarise else run(a)
