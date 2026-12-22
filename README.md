# Monetization Causal CLV Engine

![CI](https://github.com/rishichouhan905-dotcom/monetization-causal-clv-engine/actions/workflows/ci.yml/badge.svg)

An end-to-end analytics system that (1) models customer lifetime value on real retail transactions and (2) measures the **causal** effect of a pricing/bundling policy, including damage to high-value customers that revenue totals hide.

> **Read this first: the policy is simulated.**
> The transactions are real (UCI Online Retail II, 2009-12-01 to 2011-12-09). The pricing policy is **injected by a simulator** at 2011-06-01 with a *known* true effect. That is deliberate: it lets the project check whether each estimator recovers the truth, which a real policy never allows. No claim in this repository is about the real company's pricing.

---

## Headline results

| Question | Answer (all numbers from `docs/RESULTS_FACTS.md`, generated from files in `results/`) |
|---|---|
| Can the CLV model forecast purchases? | It **ranks** customers well but **over-forecasts volume** early: +46.9% purchases at the first cutoff (2010-12-01), +7.9% at the second, -5.4% at the third. A one-line carry-forward baseline has lower error at the first cutoff (purchases MAE 2.27 vs 2.92). |
| Do the causal estimators recover a planted effect? | Mostly. Two-way fixed-effects DiD: **18 of 18** single-run 95% intervals cover the true effect, and across 500 Monte Carlo replications coverage is 94.2%–97.4% in all 18 cells; the lowest value (94.2%) is Q1–Q4 weekly spend in baseline, within Monte Carlo error (about 1.0 pp) of nominal 95% (95.4%–97.4% across the four core cells in both scenarios; SE ≈ 1.0 pp at N = 500). In `hidden_degradation`, Overall spend and Overall active share underestimate the true effect by about 5 Monte Carlo SEs (about **0.25** and **0.22** of run-to-run RMSE, respectively). |
| Can a policy look fine in aggregate while hurting top customers? | Yes. In the `hidden_degradation` scenario the overall spend effect is +$1.66/customer-week (single draw; 95% CI -1.71 to +5.03, not significant; MC mean estimate +$0.20/wk, MC true mean +$0.60/wk (average bias −$0.40/wk)), while the top-spend quintile loses **3.72 pp** of its active share (one simulated draw; 95% CI -7.38 to -0.05; MC true mean −4.21 pp). |
| Which outcome detects the damage? | Active share or order frequency, not spend. For the top quintile in `hidden_degradation` (500 Monte Carlo replications), both detect the loss about 60% of the time (**61.0% ± 2.2 pp** for active share, **59.6% ± 2.2 pp** for orders); spend detects it **18.2% ± 1.7 pp** of the time. |
| Do the diagnostics fire when assumptions fail? | Yes. Under deliberately confounded assignment the pre-trend Wald test rejects (chi2 = 60.6 vs 4.1 under random assignment), TWFE is biased by +$9.31 (+195%), and the synthetic-control pre-period error rises from $5.25 to $36.59. |

---

## Screenshots

| | |
|---|---|
| ![Overview](results/screenshots/page1_overview.png) | ![CLV Explorer](results/screenshots/page2_clv_explorer.png) |
| ![Causal impact](results/screenshots/page3_causal_impact.png) | ![Policy simulator](results/screenshots/page4_policy_simulator.png) |

**Live demo:** [https://monetization-causal-clv-engine.streamlit.app](https://monetization-causal-clv-engine.streamlit.app)

---

## Architecture

```mermaid
flowchart LR
    A[UCI Online Retail II<br/>xlsx, 2 sheets] --> B[data/raw parquet]
    B --> C[dbt-duckdb<br/>staging, intermediate, marts<br/>tests]
    C --> D[CLV engine<br/>BG/NBD + Gamma-Gamma<br/>rolling-origin validation]
    C --> E[Policy simulator<br/>balanced customer-week panel<br/>known true effect]
    E --> F[Estimators<br/>TWFE DiD, event study,<br/>synthetic control, refutations]
    F --> G[Monte Carlo + confounded stress test]
    D --> H[(DuckDB + results/ + app_data/)]
    G --> H
    H --> I[Streamlit app<br/>Overview, CLV, Causal, Policy Simulator]
    H --> J[scripts/build_results_facts.py<br/>docs/RESULTS_FACTS.md]
```

Models write their outputs back as tables and files; the app only reads them. Nothing heavy runs when a user clicks.

---

## Data

- **Source:** UCI Online Retail II, a UK online gift-ware retailer (many wholesale customers).
- **Size:** 1,067,371 raw rows; after cleaning, 805,549 positive order lines and 18,744 return lines linked to **5,939 customers** (5,878 scored; 61 have returns only).
- **Revenue:** gross $17,743,429.18, returns $1,095,136.79, net $16,648,292.39 (customer layer: $16,648,292.37).
- Returns are kept as their own table and reported separately, not silently dropped.

---

## CLV validation (rolling origin)

Calibration data ends at each cutoff; the holdout runs to 2011-12-09. BG/NBD and Gamma-Gamma are fit by maximum likelihood (no penalizer).

| Cutoff | Customers | Holdout days | Purchases (actual vs predicted) | Revenue (actual vs predicted) |
|---|---|---|---|---|
| 2010-12-01 | 4,266 | 373 | 14,365 vs 21,107 (+46.9%) | $7.43M vs $10.44M (+40.6%) |
| 2011-03-01 | 4,537 | 283 | 11,787 vs 12,722 (+7.9%) | $5.88M vs $6.49M (+10.5%) |
| 2011-06-01 | 4,933 | 191 | 9,092 vs 8,597 (-5.4%) | $4.58M vs $4.32M (-5.7%) |

By segment (purchases, actual vs predicted): one-time buyers at the first cutoff 1,316 vs 2,964 (+125%), at the second +34.5%, at the third +2.7%; repeat buyers +39.0%, +5.4% and -6.2%.

**Model family does not matter here.** BG/NBD, MBG/NBD and Pareto/NBD give almost the same errors (purchases MAE at the first cutoff 2.92, 2.95 and 3.02), so the limit comes from the data (seasonality, behaviour that changes over time), not the model choice.

**Honest comparison with simple baselines (first cutoff):**

| Cohort | Metric | BG/NBD | Carry-forward | Verdict |
|---|---|---|---|---|
| All customers | Purchases MAE | 2.92 | 2.27 | baseline better |
| All customers | Spearman rank | 0.567 | 0.580 | about equal |
| All customers | Top-decile capture | 43.8% | 43.2% | about equal |
| One-time buyers | Spearman rank | 0.231 | 0.000 | BG/NBD ranks; baseline cannot |
| One-time buyers | Top-decile capture | 17.6% | 10.6% | BG/NBD ahead |

For one-time buyers BG/NBD's ranking is identical to ranking by tenure (newest first), so it adds no information beyond that rule. Across all customers the model ranks well (average actual purchases rise from 0.59 in the lowest decile to 14.7 in the highest) but predicts too many purchases in every decile.

---

## Causal results

Design: customers whose first order is before the policy date (4,933); 40% treated, assigned within spend quintiles; policy date 2011-06-01 (78 pre-weeks, 27 post-weeks); balanced customer-by-week panel of 390,939 rows. For most customers the policy lifts order rate by 15% and basket size by 10%. Top-quintile treated customers also churn: 20% cumulative over 27 weeks in `baseline`, 40% in `hidden_degradation`.

Single-run TWFE DiD vs. 500-replication Monte Carlo mean (customer and week fixed effects, standard errors clustered by customer):

| Scenario | Cohort | Outcome | This draw's true effect | Single-draw estimate (95% CI) | Monte Carlo true mean (N = 500) | Monte Carlo est. mean (N = 500) |
|---|---|---|---|---|---|---|
| baseline | All treated | Weekly spend ($) | +4.48 (single draw) | +5.50 [+2.13, +8.88] (single draw) | +3.66 (MC mean) | +3.61 (MC mean) |
| baseline | All treated | Weekly orders | +0.0057 (single draw) | +0.0087 [+0.0027, +0.0147] (single draw) | +0.0046 (MC mean) | +0.0041 (MC mean) |
| hidden_degradation | All treated | Weekly spend ($) | +1.13 (single draw) | +1.66 [-1.71, +5.03] (single draw) | +0.60 (MC mean) | +0.20 (MC mean) |
| hidden_degradation | Q1-Q4 | Weekly spend ($) | +2.95 (single draw) | +3.05 [+1.65, +4.46] (single draw) | +2.77 (MC mean) | +2.60 (MC mean) |
| hidden_degradation | Top quintile | Weekly spend ($) | -6.12 (single draw) | -3.26 [-17.27, +10.75] (single draw) | -8.04 (MC mean) | -7.98 (MC mean) |
| hidden_degradation | Top quintile | Active share (last 90 days) | -0.0379 (single draw) | -0.0372 [-0.0738, -0.0005] (one simulated draw) | -0.0421 (MC mean) | -0.0410 (MC mean) |

The full tables for all cohorts and outcomes are in `docs/RESULTS_FACTS.md` (currently reflecting an earlier 50-run snapshot; `results/monte_carlo.csv` holds the 500-run values).

**Monte Carlo (500 replications per scenario):** in `hidden_degradation`, mean bias across the four core cells (every SE shown is the standard error of the mean bias, `Mean_SE / √500`) is: Overall `weekly_spend_winsor` **−$0.40/wk** (SE $0.08/wk, **−66.7%** of the true effect +$0.60/wk), Q5 `weekly_spend_winsor` **+$0.06/wk** (SE $0.34/wk), Overall `active_last_90d` **−0.20 pp** (SE 0.04 pp), and Q5 `active_last_90d` **+0.12 pp** (SE 0.08 pp). Comparing each bias to its SE and run-to-run RMSE in `hidden_degradation`: Overall spend (−$0.40/wk, **−5.0 SE**, **−0.25 RMSE**) and Overall active share (−0.20 pp, **−4.9 SE**, **−0.22 RMSE**) are statistically detectable but about a quarter of run-to-run RMSE, while Q5 spend (+$0.06/wk, **+0.2 SE**, **+0.01 RMSE**) and Q5 active share (+0.12 pp, **+1.4 SE**, **+0.07 RMSE**) are indistinguishable from zero. In `baseline`, Overall `weekly_spend_winsor` bias is −$0.04/wk (SE $0.08/wk) and Q5 `weekly_spend_winsor` bias is −$0.07/wk (SE $0.33/wk). A single draw can differ from the Monte Carlo mean by more than the standard error; for example, the `hidden_degradation` Overall spend draw is +$1.66/wk against a Monte Carlo true mean of +$0.60/wk. Top-quintile rejection rates in `hidden_degradation`: active share **61.0% ± 2.2 pp**, orders **59.6% ± 2.2 pp**, spend **18.2% ± 1.7 pp**. In `baseline`, the Q5 spend rejection rate is **17.4% ± 1.7 pp**, against a true Q5 spend effect of **+$7.16/wk**, so the spend test is also underpowered at 500 replications in that scenario. The single-run active-share result above (p = 0.047) is borderline.

**Robustness:** event study with leads and lags (post-period mean +$5.11, SE $1.89 from the full covariance matrix, against TWFE +$5.50); joint pre-trend Wald test (chi2 = 4.13, p = 0.90, "no evidence against parallel trends"; under random assignment this holds by construction); synthetic control with 50 donor cohorts (its pre-period error is about as large as the effect, so it cannot detect effects this small); placebo date and leave-one-donor-out checks; pre-period spend deciles with Bonferroni correction.

---

## Policy simulator

Q5 waiver, 50% of top-quintile accounts waived, 27 weeks, 40% gross margin, 2% placeholder waiver fee rate (`results/monte_carlo.csv`, N = 500 replications):

- **Scenario-based net margin change (sign depends on the scenario):**
  - `baseline`: mean Q5 spend ATT **+$7.09/wk** (MC mean range +$6.52 to +$7.67), central margin **+$2,423** (range **$1,194 to $3,652**), break-even fee rate **2.38%**.
  - `hidden_degradation`: mean Q5 spend ATT **−$7.98/wk** (MC mean range −$8.56 to −$7.39), central margin **−$29,721** (range **−$30,962 to −$28,479**), **no positive break-even fee**.
  - These ranges reflect estimator precision on the Monte Carlo mean across replications, not real-world uncertainty. The simulation cannot tell which Q5 spend response is real; any real waiver needs a pilot measuring spend and churn directly.
- Q5 active-share change (`hidden_degradation`): −3.72 pp without a waiver (one simulated draw), −1.86 pp with a 50% waiver.
- Formula: `gross_margin × waived_share × n_q5 × weeks × ATT_q5_spend − waiver_fee_rate × baseline_q5_weekly_spend × waived_share × n_q5 × weeks`. Projections beyond 27 weeks are flagged as extrapolation.
- **Executive Decision Memorandum:** [Decision Memo (October 20, 2026)](docs/decision_memo.md)

---

## What I found and fixed while validating

Each item below was found by testing the system against known answers, and the fix is covered by a test or a generated report.

1. **Silent NaN-to-zero.** With a small penalizer the fitted BG/NBD parameters made a+b below 1, the library's closed form returned NaN for one-time buyers, and `nan_to_num` turned it into **zero predicted purchases**. Fix: no penalizer (a+b > 1), explicit errors instead of silent conversion, and a validated numerical fallback (agrees with the closed form to about 1e-11 and with a Monte Carlo simulation).
2. **Broken baseline.** The first "naive" baseline counted each customer's first order, over-forecasting by 220% and making the model look good. Fix: repeat-order baseline plus a carry-forward baseline.
3. **Synthetic data in place of real data.** A cached fallback file with 150,000 rows had replaced the real dataset. Fix: the loader now refuses to fall back silently and loads both sheets of the Excel file.
4. **Wrong pre-trend test.** The first Wald statistic summed squared z-scores and ignored covariance between coefficients. Fix: full-covariance Wald test.
5. **Simulator design.** A sparse panel (purchase weeks only) could not represent new orders; a pre-period order rate that counted each first order was biased by tenure; a "20% churn" setting was applied weekly, not cumulatively. Fixes: balanced panel, shrunken first-order-excluded rate, cumulative churn converted to a weekly hazard.
6. **Look-ahead in heterogeneity deciles.** They used model scores fit on data past the policy date. Fix: observed pre-period spend only.
7. **A report quoting the wrong number.** The facts script once printed a synthetic unit test's statistic as the real result. Fix: it now reads only saved result files and checks their provenance.

---

## Limitations

- The policy and its effects are simulated; real pricing effects, interference between customers and demand shifts are not modelled.
- One retailer, one dataset, two years. Seasonality (the holiday peak) is not modelled by BG/NBD and affects the first cutoff most.
- BG/NBD does not beat the carry-forward baseline on volume or overall ranking here. P(alive) is concentrated near 1 (88.4% mean), reflecting the fitted dropout parameters, so it separates customers weakly at the first cutoff.
- Random assignment makes parallel trends hold by construction; the confounded test shows the diagnostics, but real data would need a credible design.
- Weekly spend is heavy-tailed; spend effects are the hardest to detect, and the top-quintile spend result in `hidden_degradation` has low power (**18.2% ± 1.7 pp** across 500 replications).
- The 40% gross margin and the guardrail thresholds (-0.5 pp amber, -2.0 pp red) are assumptions in `config.yaml`.
- Monte Carlo uses 500 replications per scenario; for a coverage near 95%, the N-based Monte Carlo standard error is about **1.0 pp** (`sqrt(0.95 × 0.05 / 500)`).
- Policy effects are simulator inputs, so the results check estimators, not business decisions.
- The fee rate (`waiver_fee_rate = 0.02` in `config.yaml`) is an assumption (2% placeholder; break-even fee rate is reported).
- The win-back ROI card uses an assumed response rate (15% in `decision_engine.py`).
- The Monte Carlo range measures estimator precision across simulated replications, not real-world uncertainty.
- AI coding assistance (Antigravity) was used during development. Every number here is produced by committed scripts and tests.

---

## Run it

Requires Python 3.13. Place the raw file at `data/online_retail_II.xlsx` (UCI link below).

```bash
git clone https://github.com/rishichouhan905-dotcom/monetization-causal-clv-engine.git
cd monetization-causal-clv-engine
pip install -r requirements.txt
pip install -e .
make all            # data, dbt, CLV, causal, report (about 3.6 minutes on a laptop)
make app            # Streamlit app on localhost:8501
make demo           # app from small extracts in app_data/, no database needed
make test           # full test suite (needs the warehouse)
pytest -m "not slow and not fulldata"   # the fast set that CI runs
make montecarlo     # 500 replications per scenario (about two hours)
```

`make sample` creates a 5,000-row stratified sample, and `SAMPLE=1 make dbt` runs dbt on it, which is what CI uses. CI runs ruff, 13 fast tests and `dbt build` on the sample; 27 further tests need the full data. In total there are 40 tests.

## Repository layout

```
dbt_project/        staging, intermediate and mart models, tests
src/clv_causal/     warehouse build, CLV engine, Streamlit app
src/causal/         simulator, TWFE DiD, event study, synthetic control, Monte Carlo
scripts/            data download, sample creation, results-facts builder
results/            saved outputs, plots and app screenshots
app_data/           small extracts that let the app run without the database
docs/               methodology.md, decision_memo.md, RESULTS_FACTS.md
tests/              unit and integration tests
```

## Data source and license

Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D. Author and donor: Daqing Chen. Licensed CC BY 4.0. Related paper: Chen, D., Sain, S.L. and Guo, K. (2012), "Data mining for the online retail industry: A case study of RFM model-based customer segmentation using data mining", *Journal of Database Marketing and Customer Strategy Management*, doi:10.1057/dbm.2012.17. See `NOTICE`.

## Author

Rishiraj Chouhan, https://github.com/rishichouhan905-dotcom
