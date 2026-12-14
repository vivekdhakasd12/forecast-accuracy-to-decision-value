"""Thesis experiment 1c: are the baseline differences real? (week 9 plan, step 4)

Reads the daily costs from ``t2_dispatch.py`` and the hourly forecasts from
``t1_forecasts.py`` and writes

    thesis/results/t3_comparisons.csv      paired tests, 4 planned comparisons per setting
    thesis/results/t3_error_price_link.csv why accuracy is not money under real prices
    thesis/figures/t3_accuracy_vs_money.png
    thesis/figures/t3_error_cost_by_hour.png

Usage (from the repository root)::

    python thesis/experiments/t3_stats.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from riskaware_pv.config import DATA_INTERIM, ROOT, THESIS_FIGURES, THESIS_RESULTS, Config
from riskaware_pv.evaluation import stats as ST

# Planned before looking at the results (week 9 plan, sec. 8).  a is "better" if negative.
COMPARISONS = [
    ("ridge_tau", "ridge_point", "smart shortcut vs promise = forecast"),
    ("ridge_stoch", "ridge_tau", "scenarios vs smart shortcut"),
    ("ridge_point", "persistence_point", "more accurate model vs yesterday's sun"),
    ("gbm_tau", "ridge_tau", "LightGBM vs ridge (both smart shortcut)"),
]
SETTINGS = [("none", "real"), ("4mwh", "real"), ("none", "lopsided"), ("4mwh", "lopsided")]


def daily_costs(battery: str, prices: str) -> pd.DataFrame:
    """One column per policy, one row per delivery day (LightGBM seeds averaged)."""
    d = pd.read_csv(THESIS_RESULTS / f"t2_daily_{battery}_{prices}.csv")
    return d.groupby(["date", "policy"])["total_cost"].mean().unstack("policy").sort_index()


def comparisons() -> pd.DataFrame:
    rows = []
    for battery, prices in SETTINGS:
        c = daily_costs(battery, prices)
        block = []
        for a, b, label in COMPARISONS:
            r = ST.compare(c[a].to_numpy(), c[b].to_numpy())
            block.append({"prices": prices, "battery": battery, "comparison": label,
                          "a": a, "b": b, "diff_eur_per_day": r["mean"],
                          "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "p": r["p"],
                          "days": r["n"]})
        for row, p_adj in zip(block, ST.holm([r["p"] for r in block])):
            row["p_holm"] = p_adj
            row["verdict"] = ("a cheaper" if row["diff_eur_per_day"] < 0 else "b cheaper") \
                if p_adj < 0.05 else "no clear difference"
        rows += block
    return pd.DataFrame(rows)


def error_price_link(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Under one imbalance price, an error of e MWh costs e x (reBAP - DA).

    So what matters is not how big the errors are but whether they line up
    with the price spread.  Positive e means "promised too much" (short).
    """
    panel = pd.read_parquet(DATA_INTERIM / "smard_de_panel.parquet")
    spread = panel["imbalance_price_eur_mwh"] - panel["price_eur_mwh"]
    preds = pd.concat(pd.read_parquet(f) for f in
                      sorted(THESIS_RESULTS.glob("t1_predictions_*.parquet")))
    keep = {("persistence", "raw"): "yesterday's sun", ("ridge", "raw"): "ridge",
            ("gbm", "cqr"): "LightGBM", ("tso", "raw"): "grid operators"}
    nameplate = cfg.battery.pv_nameplate_mw
    rows, by_hour = [], {}
    for (model, variant), label in keep.items():
        g = preds[(preds.model == model) & (preds.variant == variant)]
        g = g.groupby(level=0)[["y", "point"]].mean()            # average the seeds
        err = (g["point"] - g["y"]) * nameplate
        s = spread.reindex(g.index)
        ok = s.notna()
        err, s = err[ok], s[ok]
        cost = err * s
        day = err.index.tz_convert("Europe/Berlin").normalize()
        rows.append({
            "forecast": label,
            "mean_abs_error_mwh_per_day": float(err.abs().groupby(day).sum().mean()),
            "corr_error_with_spread": float(np.corrcoef(err[err != 0], s[err != 0])[0, 1]),
            "error_cost_eur_per_day": float(cost.groupby(day).sum().mean()),
            "eur_per_mwh_of_error": float(cost.sum() / err.abs().sum()),
        })
        hour = err.index.tz_convert("Europe/Berlin").hour
        n_days = day.nunique()
        by_hour[label] = cost.groupby(hour).sum() / n_days
    return pd.DataFrame(rows), pd.DataFrame(by_hour).fillna(0.0)


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"yesterday's sun": "#f47230", "ridge": "#257de0", "LightGBM": "#00b894",
          "grid operators": "#666666"}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_accuracy_vs_money():
    import matplotlib.pyplot as plt
    acc = pd.read_csv(THESIS_RESULTS / "t1_accuracy.csv").set_index(["model", "variant"])
    money = pd.read_csv(THESIS_RESULTS / "t2_money.csv")
    pts = [("yesterday's sun", ("persistence", "raw"), "persistence_point"),
           ("ridge", ("ridge", "raw"), "ridge_point"),
           ("LightGBM", ("gbm", "cqr"), "gbm_point"),
           ("grid operators", ("tso", "raw"), "tso_point")]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), sharex=True)
    for ax, prices, title in zip(axes, ("real", "lopsided"),
                                 ("Real German prices", "Lopsided penalties")):
        m = money[(money.prices == prices) & (money.battery == "none")].set_index("policy")
        for label, key, policy in pts:
            x, y = acc.loc[key, "mae"], m.loc[policy, "regret"]
            ax.scatter(x, y, s=70, color=COLORS[label], edgecolor="white", linewidth=2, zorder=3)
            # ridge and LightGBM sit close together: put their labels on
            # opposite sides of whichever point is higher
            other = {"ridge": "gbm_point", "LightGBM": "ridge_point"}.get(label)
            below = other is not None and y < m.loc[other, "regret"]
            ax.annotate(label, (x, y), xytext=(-8, -13) if below else (8, 6),
                        ha="right" if below else "left",
                        textcoords="offset points", fontsize=9, color=INK)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_xlabel("Forecast error (MAE, share of capacity)", fontsize=9, color=MUTED)
        ax.set_ylim(0, 75)
        ax.set_xlim(0.015, 0.105)
        _style(ax)
    axes[0].set_ylabel("Regret (EUR per day, 2 MW plant)", fontsize=9, color=MUTED)
    fig.suptitle("Promise = forecast, no battery: does a smaller error mean less regret?",
                 fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    THESIS_FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(THESIS_FIGURES / "t3_accuracy_vs_money.png", dpi=200)
    plt.close(fig)


def fig_error_cost_by_hour(by_hour: pd.DataFrame):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    h = by_hour.loc[5:21]
    for label in ("yesterday's sun", "ridge", "LightGBM", "grid operators"):
        ax.plot(h.index, h[label], color=COLORS[label], linewidth=2, label=label,
                linestyle="--" if label == "grid operators" else "-")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    # the lines all end near zero, so a legend names them instead of end labels
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper right")
    ax.set_xlim(5, 21)
    ax.set_xticks(range(6, 22, 3))
    ax.set_xlabel("Hour of day (German time)", fontsize=9, color=MUTED)
    ax.set_ylabel("Cost of forecast errors (EUR per day)", fontsize=9, color=MUTED)
    ax.set_title("Where forecast errors cost money under real prices (2 MW plant, 2024 to Oct 2026)",
                 fontsize=11, color=INK, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(THESIS_FIGURES / "t3_error_cost_by_hour.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    cfg = Config.load(ROOT / "configs" / "thesis.yaml")
    pd.set_option("display.width", 220)
    comp = comparisons()
    comp.to_csv(THESIS_RESULTS / "t3_comparisons.csv", index=False)
    print(comp[["prices", "battery", "comparison", "diff_eur_per_day", "ci_lo", "ci_hi",
                "p_holm", "verdict"]].round(3).to_string(index=False))
    link, by_hour = error_price_link(cfg)
    link.to_csv(THESIS_RESULTS / "t3_error_price_link.csv", index=False)
    by_hour.to_csv(THESIS_RESULTS / "t3_error_cost_by_hour.csv")
    print()
    print(link.round(3).to_string(index=False))
    fig_accuracy_vs_money()
    fig_error_cost_by_hour(by_hour)
    print("\nfigures written to", THESIS_FIGURES)
