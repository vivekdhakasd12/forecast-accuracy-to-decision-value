# Week 9 plan: the baselines

**What a baseline is:** the best "normal" way of doing things. Every decision-focused
model in weeks 10 to 15 has to beat these numbers, so they must be strong and fair.
If the baselines are weak, any win later means nothing.

---

## 1. Who makes the decision

A **2 MW solar generator** in Germany selling in the day-ahead market. This matches the
exposé ("a renewable generator trading in the European day-ahead market"). Its output
is German solar scaled down to 2 MW.

Case Study 1 used a household-like site with its own electricity use. The thesis drops
that and looks at a pure generator, which is what the exposé describes.

Two versions:

| Version | Battery | Why |
|---|---|---|
| Plain plant | none | the textbook case |
| Plant + battery | 4 MWh, 1 MW | where money-trained models are expected to win |

## 2. How the years are split

| Period | Use | Length |
|---|---|---|
| Jan 2019 to Dec 2022 | **training**: models learn; penalties are measured | 4 years |
| Jan to Jun 2023 | **tuning**: choose settings, never used to report results | 6 months |
| Jul to Dec 2023 | **calibration**: fix the forecast ranges (conformal) | 6 months |
| Jan 2024 to Oct 2026 | **testing**: every reported number comes from here | 34 months, about 1,030 days |

During testing, models are retrained **every 3 months** on all data up to that point, as a
real operator would. The test period is reported in two parts: up to Sep 2025, and Oct 2025
onwards, when the market switched to 15-minute products.

## 3. The baselines

| # | Forecast | How it makes the promise | Role |
|---|---|---|---|
| B0 | Perfect foresight | knows tomorrow's sun | the unbeatable lower bound: defines "regret" |
| B1 | Yesterday's sun (persistence) | promise = forecast | the floor: anything worse is useless |
| B2 | Ridge regression (Case Study 1's best) | promise = forecast | the "normal" way |
| B3 | Ridge with forecast ranges + conformal | promise at the **best level for each hour**, from the measured penalties | the "smart shortcut" |
| B4 | LightGBM with forecast ranges + conformal | same as B3 | a stronger, non-linear model |
| B5 | B3's ranges turned into scenarios | optimiser weighs many possible tomorrows | the classic two-stage method |
| B6 | The grid operators' own forecast | promise = their forecast | a reference only: it is published after the noon deadline, so it is not a fair competitor |

The decision-focused models later get the **same data, same years, same tuning effort**.

## 4. Prices

| Setting | Promise is made with | Settled with |
|---|---|---|
| **Real German market** (main) | today's day-ahead prices + measured penalties | the real day-ahead and real imbalance prices |
| **Lopsided penalties** (exposé style) | day-ahead price, short costs much more than long | the same stylised prices |

The second setting shows the mechanism clearly. The first shows what it is worth in reality.

## 5. How they are judged

**Accuracy** (does the forecast match the sun?)
- average error (MAE)
- quality of the forecast range (CRPS)
- does the 90% range really contain the truth 90% of the time?

**Money** (does acting on it pay?)
- cost per day in euros
- **regret**: cost minus the perfect-foresight cost (lower is better)
- share of the gap to perfect foresight that is closed

**Is a difference real or luck?**
- compare models day by day on the same days
- 95% confidence intervals by block bootstrap (resampling whole weeks)
- a Diebold-Mariano test on the daily cost differences
- LightGBM run with 5 random seeds; ridge has no randomness

## 6. What comes out

- `thesis/experiments/t1_baselines.py`: one script, run with one VS Code button
- `thesis/results/`: an accuracy table, a money table, daily costs
- two figures: accuracy against money, and cost by hour of day

## 7. Steps (one at a time, each checked with you)

1. **Year split and retraining schedule**, with a test that no test day leaks into training
2. **Forecasts**: train B1 to B4 and B6, and report the accuracy table
3. **Generator settlement**: turn forecasts into promises and euros under both price settings
4. **Statistics and figures**: confidence intervals, tests, the two plots
5. **Write-up**: a short results note in plain words, ready to reuse in the thesis

## 8. What we expect (written down now, so we can't move the goalposts later)

- **Accuracy:** B3 and B4 close to each other, both far better than B1.
  B6 (grid operators) is best, because it has later information.
- **Plain plant, real prices:** the smart shortcut (B3) beats B2 only slightly, because
  German penalties are nearly balanced (best promise level 0.42 to 0.60).
- **Plant with battery:** B5 (scenarios) should beat B3, because the battery links the hours.
- **Lopsided penalties:** B3 clearly beats B2. That is the newsvendor effect from the exposé.
