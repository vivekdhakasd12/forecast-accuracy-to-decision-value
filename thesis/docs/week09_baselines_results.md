# Week 9 results: the baselines

**In one sentence:** under real German prices, a more accurate solar forecast did not
earn more money, and under lopsided penalties the choice of *how to promise* mattered
more than the choice of forecasting model.

Everything here comes from the test period, January 2024 to October 2026 (1,035 days),
which no model saw during training. The plan this note answers is in
[week09_baselines_plan.md](week09_baselines_plan.md).

---

## 1. The setup, briefly

A 2 MW solar plant in Germany promises tomorrow's hourly output at noon today. Whatever
it gets wrong is settled at the imbalance price. We test it with no battery and with a
4 MWh battery, and under two price settings:

- **Real prices:** real day-ahead and real imbalance prices.
- **Lopsided penalties:** being short costs 60 EUR/MWh, being long costs 15 EUR/MWh.

**Regret** is the money lost per day compared with a plant that knows tomorrow's sun
perfectly. Lower is better. Zero is unbeatable.

## 2. Accuracy: who forecasts the sun best

Daylight hours only. Error is in units of plant capacity (0.07 means 7% of full power).

| Forecast | Average error (MAE) | Better than yesterday's sun | 90% range really contains |
|---|---|---|---|
| Grid operators (reference) | 0.026 | 70% | no range published |
| LightGBM | 0.073 | 16% | 87% (76% before the conformal fix) |
| Ridge | 0.075 | 14% | 87% |
| Yesterday's sun | 0.087 | 0% | 87% |

- Ridge and LightGBM are close. LightGBM's five random seeds agree almost exactly
  (spread 0.0001), so the result is not luck.
- The grid operators' forecast is about three times more accurate, but it is published
  after the noon deadline and uses weather data we do not have. It is a reference, not
  a competitor.
- The 90% ranges cover 87% after the conformal fix. Close to the target but still
  slightly too narrow. The later calibration chapter picks this up.
- Accuracy is the same before and after the switch to 15-minute products in
  October 2025.

## 3. Money: regret in EUR per day

| How the promise is made | Real, no battery | Real, battery | Lopsided, no battery | Lopsided, battery |
|---|---|---|---|---|
| Grid operators (reference) | 28.0 | 21.4 | 20.6 | 19.7 |
| Yesterday's sun | 35.2 | 32.8 | 67.4 | 64.5 |
| Ridge, promise = forecast | 38.8 | 31.6 | 57.0 | 55.2 |
| Ridge, smart shortcut | 38.6 | 31.1 | 43.7 | 42.0 |
| Ridge, scenarios | 36.4 | 31.4 | 46.3 | 44.2 |
| LightGBM, promise = forecast | 40.9 | 32.7 | 52.3 | 51.0 |
| LightGBM, smart shortcut | 40.8 | 32.2 | 42.9 | 41.9 |

For scale: the perfect-foresight plant earns about 434 EUR per day without a battery
and about 748 EUR per day with one. So the baselines lose roughly 3 to 15% of the
possible income.

"Smart shortcut" means promising at the best level for each hour, worked out from the
penalties measured on the training years, instead of promising the forecast itself.

## 4. Which differences are real

Each comparison is day by day on the same 1,035 days, with a 95% range from resampling
whole weeks and a correction for running four tests per setting.

| Comparison | Real prices | Lopsided penalties |
|---|---|---|
| Smart shortcut vs promise = forecast | no clear difference (0.2 EUR/day) | shortcut cheaper by 13.4 EUR/day (range 10.2 to 16.5) |
| Scenarios vs smart shortcut | no clear difference | shortcut cheaper by 2.6 EUR/day (range 1.6 to 3.6) |
| Ridge vs yesterday's sun | no clear difference | ridge cheaper by 10.4 EUR/day (range 7.5 to 13.0) |
| LightGBM vs ridge | no clear difference | no clear difference |

The battery version gives the same verdicts in every row.

**Under real prices nothing separates the baselines.** All eight comparisons end in
"no clear difference". The daily money swings are large compared with the gaps between
models.

## 5. The main finding: fewer errors, but more expensive ones

Without a battery and under real prices, yesterday's sun has the *lowest* regret of
the three fair baselines (35.2), even though it is the *least* accurate. The gap is
not statistically clear, so the honest reading is "accuracy bought nothing", not
"worse forecasts are better".

Why? Each MWh of error does not cost the same for every forecast:

| Forecast | Error per day (MWh) | Cost per MWh of error (EUR) |
|---|---|---|
| Yesterday's sun | 2.16 | 19 |
| Ridge | 1.86 | 25 |
| LightGBM | 1.80 | 26 |
| Grid operators | 0.64 | 46 |

The better the forecast, the more each remaining mistake costs. The reason is how the
imbalance price works. It moves against you when the whole country is wrong in the same
direction. Earlier we measured this: the imbalance price sits about 23 EUR/MWh below
the day-ahead price when Germany produces more solar than forecast, and about
23 EUR/MWh above when it produces less.

A good model removes the easy, random errors. What is left are the days when everyone
is surprised together, and those are exactly the days the price punishes. Yesterday's
sun makes many errors, but they are random compared with the country's surprise, so
they often cost little or even pay.

This is the gap the thesis is about: **a model trained only to be accurate has no idea
which of its errors are expensive.** A model trained on money can learn it.

The figure [t3_accuracy_vs_money.png](../figures/t3_accuracy_vs_money.png) shows
accuracy against regret. The figure
[t3_error_cost_by_hour.png](../figures/t3_error_cost_by_hour.png) shows that almost all
of the cost sits in the middle of the day.

One caveat on the table above: the cost per MWh is a simplified calculation that
ignores the battery and switching the plant off at negative prices. The regret numbers
in section 3 are the full calculation.

## 6. What we predicted and what happened

The predictions were written down before any model was run.

| Prediction | Outcome |
|---|---|
| Ridge and LightGBM close, both better than yesterday's sun, grid operators best | **Held.** Though "far better" was too strong: the gain is 14 to 16%. |
| Real prices, no battery: the smart shortcut beats promise = forecast only slightly | **Held.** 0.2 EUR/day, not distinguishable from zero. |
| Lopsided penalties: the smart shortcut clearly beats promise = forecast | **Held.** 13.4 EUR/day, about a quarter of the regret. |
| With a battery, scenarios beat the smart shortcut | **Did not hold.** No difference under real prices, and the shortcut is 2.3 EUR/day cheaper under lopsided penalties. |

And one thing we did not predict at all: that under real prices the more accurate
models would not beat yesterday's sun on money.

On the failed prediction: the scenario method draws its scenarios from the same
forecast ranges as the shortcut, treats the hours as independent, and uses a small
number of scenarios. A battery only helps if you know *how the hours of the day move
together*, and these scenarios do not carry that. Better scenarios are a possible
improvement, but this baseline is the standard textbook version and stays as it is.

## 7. What this means for the next weeks

1. **The target to beat is clear.** Under lopsided penalties: 43 EUR/day (no battery)
   and 42 EUR/day (battery). Under real prices: about 35 to 39 EUR/day without a
   battery and 31 to 33 with one.
2. **The real-price setting is where money-trained models can show something new.**
   The grid operators' 28 EUR/day shows the room that better information leaves. The
   interesting question is how much of the remaining cost a model can avoid by learning
   *when* errors are expensive, without becoming more accurate.
3. **The lopsided setting will be hard to win.** With no battery, the smart shortcut is
   already the mathematically best promise for a given forecast range. A money-trained
   model can only win there by producing better ranges.
4. **Small differences need many days to prove.** Under real prices a model needs to
   win by several EUR/day before the test can see it.

## 8. Limits to state openly

- The models use default settings. The tuning period (January to June 2023) has not
  been used yet. The money-trained models must get the same treatment.
- Fair forecasts use only calendar, past solar output and past market data. There is
  no weather forecast as input, which is why they are far behind the grid operators.
- The plant is German solar scaled down to 2 MW, so it behaves like the national
  average. A single real plant is noisier and less tied to the national surprise.
- The plant is assumed too small to move prices.
- From October 2025 the day-ahead market has 15-minute products. We use hourly
  averages.
- On about 320 days under real prices a baseline beats perfect foresight. That is
  expected: perfect foresight knows the sun, not the imbalance price, so being wrong
  in a lucky direction can pay.

## 9. How to reproduce

```bash
make thesis-forecasts
```

```bash
make thesis-dispatch
```

```bash
PYTHONPATH=src .venv/bin/python thesis/experiments/t3_stats.py
```

Tables land in `thesis/results/` and figures in `thesis/figures/`.
