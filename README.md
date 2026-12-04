# Topological Quant Capstone

Can the *shape* of market behaviour help forecast market stress?

This project builds a full pipeline that turns daily stock returns into **topological
features** (persistent homology) and **dynamic correlation graphs**, feeds them to a
**spatial-temporal graph neural network** (GAT + GRU), tests whether that beats simple
volatility baselines at forecasting high-volatility weeks, and then tests whether any of
it improves **portfolios** in leak-free backtests.

**Main findings**
- **Forecasting:** under strict walk-forward evaluation (2023–2025, multiple seeds,
  block-bootstrap intervals), **topological features did not detectably improve stress
  forecasts beyond current volatility**, and no learned model reliably beat a simple
  5-day volatility rule. Neither compressing the features nor switching to focal loss
  changed this.
- **Portfolios:** across two periods and five rebalancing schedules, **no strategy reliably
  beat equal weight or buy-and-hold.** Perfect stress forecasts would have added about
  +0.25 Sharpe, but no real signal captured that value consistently. Two strategies that
  looked like clear winners in one test **reversed** in an out-of-period check. The most
  durable effect was modest: a simple, adaptive volatility alarm **reduced drawdowns in
  9 of 10 tests**, at a return cost in some periods, behaving like insurance rather than
  extra return.

The sections below show how this was tested and why it is likely the case.

## Status
- ✅ **Phase 1: Topological feature pipeline**
- ✅ **Phase 2: Graph dataset & data loaders**
- ✅ **Phase 3a: Model, walk-forward evaluation, baselines & topology tests**
- ✅ **Phase 3b: Portfolio optimization (cvxpy), backtests & robustness checks**

## Pipeline Overview

```
prices → log returns → 30-day windows ─┬─→ Z-scored point clouds → persistent homology (H0, H1)
                                       │       ├─→ persistence landscapes      → topo (1, 300)
                                       │       └─→ 8 summary statistics        → topo (1, 8)
                                       ├─→ correlation graph → edges (2, E), weights (E, 1)
                                       ├─→ node features → x (10, 4)
                                       └─→ forward 5-day volatility → label y
                                                     ↓
           sequences of 5 consecutive daily graphs (1,216 samples) → GAT + GRU → stress probability
```

## Scripts

### Phase 1: Topology
| Script | What it does |
|---|---|
| `scripts/data_loader.py` | Downloads adjusted prices for 10 S&P 500 stocks (2021–2025) via `yfinance` and computes daily log returns |
| `scripts/windowing.py` | Builds 1,225 overlapping 30-day windows with `sliding_window_view`, each labelled by its **end date** |
| `scripts/point_cloud.py` | Z-scores each asset within a window and computes the 30 × 30 Euclidean distance matrix |
| `scripts/topology.py` | Runs Vietoris–Rips persistent homology with `ripser` to extract H0 (clusters) and H1 (loops) |
| `scripts/vectorize.py` | Converts persistence diagrams into fixed-size persistence landscapes (3 layers × 50 points per dimension) |
| `scripts/build_topo_dataset.py` | Saves the 300-number landscape for every window to `data/topo_features.pt` |
| `scripts/build_topo_summary.py` | Saves 8 compressed topology statistics per window to `data/topo_summary.pt` |

### Phase 2: Graphs & Data Loading
| Script | What it does |
|---|---|
| `scripts/graph_edges.py` | Computes each window's 10 × 10 Pearson correlation matrix and keeps edges with \|ρ\| ≥ 0.3 in PyG COO format |
| `scripts/build_graph.py` | Builds a PyG `Data` object per window: node features `x`, correlation edges, and graph-level `topo` |
| `scripts/dataset.py` | `MarketGraphDataset`: sequences of 5 consecutive graphs, labelled by the last day's forward volatility, with look-ahead checks |
| `scripts/dataloaders.py` | Chronological train / validation / test split with a 39-window embargo and a train-only threshold |

### Phase 3a: Model & Evaluation
| Script | What it does |
|---|---|
| `models/tgnn.py` | `TopologicalGNN`: two-layer multi-head GAT (with correlation edge attention) + topology MLP, fused per day, then a GRU over 5 days |
| `models/losses.py` | Focal loss + L1 penalty on the topology encoder, with stability and weighting checks |
| `scripts/normalization.py` | Standardizes node features and topology using **training-window statistics only** |
| `scripts/walk_forward.py` | Walk-forward folds (one per test year) with embargo gaps, per-fold thresholds and scalers |
| `scripts/evaluation.py` | Volatility baselines and metrics (PR-AUC, ROC-AUC, precision, recall) |
| `scripts/train.py` | Training loop with AdamW weight decay, early stopping, train-vs-validation tracking, and a choice of BCE or focal loss |
| `scripts/run_walk_forward.py` | Runs the full GNN comparison across folds and seeds, with verdicts and an overfitting report |
| `scripts/topo_value_test.py` | Logistic regression test of topology's value beyond volatility, with block-bootstrap intervals |
| `scripts/build_topo_variants.py` | Topology summary features on Z-scored, globally scaled and raw point clouds |
| `scripts/topo_zscore_test.py` | Tests whether Z-scoring is why topology did not help |

### Phase 3b: Portfolios
| Script | What it does |
|---|---|
| `scripts/backtest.py` | Leak-free backtest engine: weekly rebalancing, price drift, transaction costs, cash, metrics, and five self-checks (including no look-ahead) |
| `scripts/strategies.py` | Equal weight, buy-and-hold, inverse volatility, minimum variance (cvxpy), graph centrality, HRP, and alarm overlays |
| `scripts/make_predictions.py` | Out-of-sample stress forecasts for 2023–2025 from walk-forward models, with equal alarm budgets |
| `scripts/run_backtests.py` | Runs every strategy, compares them with equal weight, and checks robustness across rebalancing schedules |
| `scripts/plot_results.py` | Final figures: equity curves and the two-period robustness chart |

**Universe:** AAPL, MSFT (tech) · JPM, GS (financials) · XOM, CVX (energy) ·
UNH, JNJ (healthcare) · PG, WMT (consumer staples)

## Prediction Target
For a sample whose last day is *t*, the label looks **only** at days *t+1 … t+5*:
- Compute the standard deviation of the equal-weighted basket's daily returns over those 5 days.
- Label **y = 1 ("stress")** if it is at or above the **85th percentile of the training period**, otherwise **y = 0**.
- The threshold is recomputed from each fold's training data only.

## Graph & Model Design
Each trading day becomes one graph; each sample is a sequence of **5 consecutive daily graphs**.

| Component | Shape | Content |
|---|---|---|
| Nodes | 10 | One per stock |
| Node features `x` | (10, 4) | 5-day return, 30-day volatility, 30-day cumulative return, last-day return |
| Edges | (2, E), (E, 1) | Stock pairs with \|ρ\| ≥ 0.3 in both directions, weighted by correlation |
| Topology `topo` | (1, 300) or (1, 8) | Persistence landscape, or 8 summary statistics |
| Label `y` | scalar | Stress in the 5 trading days after the last graph |

| Model part | Parameters (landscape) | Parameters (summary) |
|---|---|---|
| Graph encoder: 2 × GATConv, 4 heads, `edge_dim=1` | 5,056 | 5,056 |
| Topology encoder (MLP) | 21,536 | 2,848 |
| Temporal encoder: GRU over 5 days | 9,472 | 9,472 |
| Classification head | 545 | 545 |
| **Total** | **36,609** | **17,921** |

The 8 topology summary statistics are: `h0_max_death`, `h0_mean_death`, `h0_std_death`, `h1_count`,
`h1_max_life`, `h1_total_life`, `h1_mean_birth` and `h1_entropy` (persistent entropy of H1 lifetimes).

## Evaluation Design

### Why not a single train/test split
A chronological 70/15/15 split left the test block (Jul–Dec 2025) with **zero stress windows**
under the training threshold, so it could not measure stress detection at all. Evaluation therefore
uses **walk-forward folds**.

### Walk-forward folds
For each test year, the model trains on everything before it. About 6 months of validation
(for early stopping and choosing the alarm threshold) sit between training and test, with a
**39-window embargo** (30-day window + 4 extra days of sequence history + 5-day horizon) on each side.
No trading day appears in both an earlier block's label and a later block's input; this is
checked with calendar dates for every fold.

| Fold | Train | Validation | Test | Test stress |
|---|---|---|---|---|
| 2023 | 265 samples (2021-02 → 2022-03), 15.1% stress | 2022-05 → 2022-11, **61.9%** stress | 250 samples | 20 (8.0%) |
| 2024 | 515 samples (2021-02 → 2023-03), 15.1% | 2023-05 → 2023-11, 0.8% | 252 samples | **4 (1.6%)** |
| 2025 | 767 samples (2021-02 → 2024-03), 15.0% | 2024-05 → 2024-11, 4.8% | 245 samples | 23 (9.4%) |

The 2024 fold has only 4 stress samples, so its scores are very noisy.

### Leakage controls
- Every window is labelled by its **closing date**; labels use only days strictly **after** it.
- Stress thresholds, feature standardization and baseline fits all use **training data only**.
- Splits are chronological; neighbouring samples (which share 29 of 30 days) never straddle a boundary.

### Baselines
- **vol5_rule:** the current 5-day basket volatility, used directly as the stress score (no fitting).
- **vol_logistic:** logistic regression on log 5-day and 30-day basket volatility, fit on training data.

Volatility tends to persist ("volatility clustering"), so these are strong, honest baselines.

### Metrics
**PR-AUC** (average precision) is the primary metric, since stress is rare. Always predicting "calm"
scores high accuracy but detects nothing, so accuracy is not used. ROC-AUC, precision and recall are
also reported, with alarm thresholds chosen on **validation**, never on test.

## Results

### 1. GNN with persistence landscapes (3 seeds)
Mean test PR-AUC over the three folds:

| Model | Seed 42 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| GAT + GRU, no topology | 0.213 | 0.230 | 0.213 | **0.219** |
| vol5_rule | 0.211 | 0.211 | 0.211 | **0.211** |
| vol_logistic | 0.138 | 0.138 | 0.138 | 0.138 |
| GAT + GRU + 300-number landscape | 0.175 | 0.106 | 0.096 | **0.126** |

Removing the landscape **improved** results in every seed (+0.038, +0.125, +0.117). With it, the model
memorized its training data within 5–10 epochs (training PR-AUC 0.94–0.999) while validation worsened.

### 2. GNN with 8 compressed topology features (3 seeds)

| Model | Mean test PR-AUC | Seed range |
|---|---|---|
| vol5_rule | **0.211** | fixed |
| GAT + GRU, no topology | 0.197 | 0.137 – 0.242 |
| GAT + GRU + 8 summary features | 0.160 | 0.138 – 0.179 |
| vol_logistic | 0.138 | fixed |

Compression **removed the memorization** (average training PR-AUC 0.63, down from 0.94–0.999) but did
**not** improve test performance: topology changed mean PR-AUC by −0.037 and helped in only 1 of 3 seeds.

(The no-topology model scores slightly differently between the two experiments because the second
run also reseeds the training shuffle for each seed. That difference is itself a reminder of how
sensitive small-data models are.)

### 3. Logistic regression test: does topology add anything beyond volatility?
No neural network and no random seeds: the same folds and thresholds, with plain logistic regressions.

| Model | Mean PR-AUC | Mean ROC-AUC |
|---|---|---|
| Volatility only | **0.138** | 0.591 |
| Topology only (8 features) | 0.090 | 0.632 |
| Volatility + topology | 0.117 | **0.663** |
| Volatility + topology + 5-day changes | 0.096 | 0.573 |

A **block bootstrap** over test days (2,000 resamples, 10-day blocks, since labels overlap) estimates
the uncertainty of the difference:

| Comparison | Δ mean PR-AUC | 90% interval | Topology helps in |
|---|---|---|---|
| Volatility + topology vs. volatility only | −0.021 | [−0.093, +0.047] | 31% of resamples |
| + 5-day changes vs. volatility only | −0.043 | [−0.115, +0.023] | 13% of resamples |

Both intervals include zero: **no detectable improvement** from topology.

Some topology patterns were **stable across all three training periods** (same coefficient sign every fold):
- `h1_max_life` **positive**: one long-lived loop → higher stress probability
- `h1_total_life` **negative**: many small loops → lower stress probability
- `h0_std_death` **negative**: uneven cluster merges → lower stress probability

These patterns are interpretable but did not translate into better test forecasts.

### 4. Focal loss vs. class-weighted BCE (3 seeds)
Focal loss (α = 0.75, γ = 2) with a light L1 penalty on the topology encoder (λ = 1e-5), against the
class-weighted BCE used everywhere else. Each seed starts both losses from identical weights and batch order.

| Loss (8 summary features) | Mean test PR-AUC | Seed range | ROC-AUC |
|---|---|---|---|
| Class-weighted BCE | 0.160 | 0.138 – 0.179 | 0.680 |
| Focal + L1 | 0.157 | 0.154 – 0.161 | 0.687 |

Focal loss changed mean PR-AUC by **−0.003** and helped in only 1 of 3 seeds: **no detectable difference**.
Class imbalance is therefore not the bottleneck; the class-weighted BCE already handles it. The BCE numbers
exactly reproduce the earlier run with the same seeds, confirming the experiments are reproducible.

The suggested L1 strength of λ = 1e-4 was rejected: at the start of training it made up about half of the
total loss (52% on this data), overpowering the prediction signal.

## Portfolio Backtests (Phase 3b)

### Setup
- **Period:** 2023–2025 (the walk-forward test years, so model forecasts are out of sample), plus an
  out-of-period check on Sep 2021 – Dec 2022.
- **Rules:** a decision at the close of day *t* sees data up to *t* only and earns returns from *t*+1;
  weights drift with prices between weekly rebalances; 10 bps per unit of turnover; long-only; cash
  earns 4.5% a year (2% for 2021–2022).
- **Self-checks** run before every backtest: equal weight matches the plain daily average, buy-and-hold
  matches each stock's own growth, cash earns exactly the cash rate, costs lower returns, and no
  decision ever sees the day it is applied.
- **Robustness:** every strategy is rerun with the weekly schedule shifted by 0–4 days. A result that
  holds on only some schedules depends on timing luck.

### Strategies
| Family | Strategy | Idea |
|---|---|---|
| Baselines | Equal weight, buy-and-hold | 1/N, rebalanced weekly or never |
| Risk-based | Inverse volatility, minimum variance (cvxpy, Ledoit–Wolf, 25% cap) | Lower predicted risk |
| Graph-aware | Graph centrality, Hierarchical Risk Parity | Less weight on tightly connected stocks; risk spread across correlation clusters |
| Stress forecasts | Vol rule, logistic, GNN, GNN + topology | 50% in cash when an out-of-sample forecast alarms (equal alarm budgets) |
| Rolling alarms | Volatility alarm, topology (longest H1 loop) alarm | **Identical** rule (above the 85th percentile of the past 2 years); only the input differs |
| Ceiling | Perfect foresight | Uses the true stress labels: not tradable, shows the most a perfect forecast could add |

### Results, 2023–2025 (one schedule)
| Strategy | Yearly growth | Volatility | Sharpe | Max drawdown | Turnover / yr |
|---|---|---|---|---|---|
| Equal weight | 18.0% | 12.3% | 1.05 | −14.3% | 1.40 |
| Buy and hold | 19.7% | 12.8% | 1.12 | −17.2% | 0.34 |
| Inverse volatility | 15.3% | 11.7% | 0.90 | −14.2% | 2.40 |
| Minimum variance | 9.1% | 10.9% | 0.44 | −12.4% | 4.02 |
| Graph centrality | 13.3% | 12.6% | 0.70 | −19.1% | 5.05 |
| Hierarchical risk parity | 11.9% | 11.4% | 0.66 | −13.1% | 6.44 |
| GNN forecast alarm | 15.0% | 11.8% | 0.87 | −16.0% | 4.88 |
| GNN + topology forecast alarm | 16.4% | 11.8% | 0.97 | −16.0% | 3.94 |
| Volatility alarm (rolling) | 18.7% | 10.8% | 1.23 | −7.7% | 3.90 |
| Topology alarm (H1 loop) | 16.3% | 12.0% | 0.95 | −16.0% | 5.22 |
| Perfect foresight (not tradable) | 18.4% | 10.2% | 1.28 | −8.8% | 3.59 |

![Equity curves 2023-2025](results/equity_curves.png)

### Robustness: two periods × five rebalancing schedules
Gain over equal weight, averaged over the five schedules (count = schedules where it helped):

| Strategy | Sharpe 2023–25 | Sharpe 2021–22 | Drawdown 2023–25 | Drawdown 2021–22 |
|---|---|---|---|---|
| Perfect foresight (not tradable) | **+0.25 (5/5)** | n/a | **+5.3 pts (5/5)** | n/a |
| Volatility alarm (rolling) | +0.13 (5/5) | −0.16 (1/5) | +5.2 pts (5/5) | +2.0 pts (4/5) |
| Buy and hold | +0.07 (5/5) | +0.12 (5/5) | −3.0 pts (0/5) | +0.5 pts (5/5) |
| Logistic forecast alarm | +0.04 (4/5) | n/a | +0.2 pts (3/5) | n/a |
| Vol-rule forecast alarm | +0.00 (2/5) | n/a | +1.3 pts (3/5) | n/a |
| GNN + topology forecast alarm | −0.03 (1/5) | n/a | −0.9 pts (0/5) | n/a |
| Topology alarm (H1 loop) | −0.12 (0/5) | +0.14 (4/5) | −1.4 pts (0/5) | +1.5 pts (5/5) |
| GNN forecast alarm | −0.14 (0/5) | n/a | −1.1 pts (0/5) | n/a |
| Inverse volatility | −0.16 (0/5) | −0.06 (0/5) | −0.1 pts (2/5) | −0.7 pts (0/5) |
| Hierarchical risk parity | −0.35 (0/5) | −0.12 (0/5) | +0.9 pts (5/5) | −1.2 pts (0/5) |
| Graph centrality | −0.39 (0/5) | +0.07 (5/5) | −5.6 pts (0/5) | +2.1 pts (5/5) |
| Minimum variance | −0.61 (0/5) | −0.23 (0/5) | +1.8 pts (5/5) | −0.9 pts (0/5) |

(Model forecasts exist only for 2023–2025, so forecast-based alarms have no 2021–2022 result.)

![Robustness across periods and schedules](results/robustness_two_periods.png)

### What the backtests show
1. **A striking result disappeared under a simple check.** On the original schedule the vol-rule forecast
   alarm raised Sharpe by +0.17 and cut the drawdown from −14.3% to −8.8%. Shifting the trading day by
   1–3 days erased the gain (average +0.00, helped on 2 of 5 schedules): it was timing luck around April 2025.
2. **Rankings flip between periods.** The rolling volatility alarm was robust in 2023–2025 (5/5) but lowered
   Sharpe in 2021–2022 (1/5); the topology alarm and graph centrality did the opposite. When a strategy's
   ranking reverses between periods, its success mostly reflects which few events occurred.
3. **Perfect stress forecasts would help, robustly** (+0.25 Sharpe, +5.3 drawdown points, 5/5), so the idea of
   de-risking before stress weeks is sound. The bottleneck is the forecast: the GNN alarms hurt on almost
   every schedule (too many false alarms in 2023, missed April 2025).
4. **Adaptive thresholds mattered more than model sophistication.** The volatility alarm with a rolling,
   two-year threshold reduced drawdowns in 9 of 10 tests; the same input with a fixed training-period
   threshold was fragile. Its cost is return in some periods: insurance, not extra return.
5. **Same rule, different input:** the topology alarm and the volatility alarm use identical logic. In
   2023–2025 the topology version hurt on every schedule while the volatility version helped, which agrees
   with the forecasting result that the useful information sits in volatility, not topology.
6. **"Uncorrelated" is not "safe."** Graph centrality gave UNH the largest weight (15.5%) because UNH was
   often isolated in the correlation graph, but it was isolated because of its own bad news, and it was
   one of the worst stocks of 2025.
7. **Risk-based portfolios lost Sharpe in both periods.** Minimum variance and HRP lowered drawdowns in
   2023–2025 but not in 2021–2022, and all three tilted toward the same defensive stocks (JNJ, PG, WMT). Buy-and-hold was the only strategy to beat
   weekly equal weight on Sharpe in all 10 tests, and it trades the least.

## Conclusions
1. **No learned model reliably beat a simple 5-day volatility rule.** The best GNN (graph only, no topology)
   matched it within seed-to-seed noise.
2. **Topological features did not detectably improve stress forecasts** beyond volatility. This holds in
   three independent tests: GNN with landscapes, GNN with summary statistics, and bootstrapped
   logistic regression, and it does not change with the training loss.
3. **The 300-number landscape caused severe overfitting** with only 265–767 training samples per fold.
   Compressing it to 8 statistics fixed the overfitting but not the lack of signal.
4. **Topology may carry weak general information** about market state (higher ROC-AUC), but it does not
   help pick out the stress weeks themselves (PR-AUC).
5. **Focal loss did not help**, so class imbalance is not what limits performance.
6. **Results for individual folds vary strongly with the random seed** (e.g. 0.14 to 0.41 for the same model
   and fold), so single-run results should not be trusted.
7. **In portfolios, nothing reliably beat equal weight or buy-and-hold** across two periods and five
   rebalancing schedules. Perfect stress foresight would add about +0.25 Sharpe; no real signal captured it.
8. **Robustness checks change conclusions.** Two apparent winners (the vol-rule forecast alarm and the rolling
   volatility alarm) did not survive schedule shifts or an out-of-period test on Sharpe. The durable,
   modest effect is drawdown reduction from an adaptive volatility alarm (9 of 10 tests), at a cost in return.
9. **Z-scoring was not the reason topology failed.** Z-scored topology still tracks volatility through the
   shape of co-movement (correlation up to −0.82), and keeping the volatility level did not detectably help.
   Topology's information largely overlaps with volatility; any extra value is too small to detect with three
   test years.

### What I would say in one sentence
A carefully tested topological graph neural network did not beat simple volatility rules at forecasting
stress or at building portfolios. The value of the project is in the evaluation: walk-forward splits,
embargoes, seeds, bootstrap intervals, an oracle ceiling, and robustness checks that overturned results
which looked convincing at first.

### Why topology did not help: testing the Z-scoring hypothesis
**Hypothesis:** each window is Z-scored per stock so that volatile stocks do not dominate the geometry.
That removes the **volatility level**, the strongest predictor of forward volatility, so perhaps the
topology could not see what mattered.

**Test** (`build_topo_variants.py`, `topo_zscore_test.py`): the 8 topology features were recomputed on
three versions of every point cloud: **Z-scored** (original), **globally scaled** (the whole window divided
by one number: keeps which stocks are more volatile, removes the overall level) and **raw** (keeps the
level). The same walk-forward logistic regressions and block bootstrap were then run for each.

**Finding 1: Z-scored topology was never blind to volatility.** Correlation of each feature with the
window's basket volatility:

| Feature | Z-scored | Global | Raw |
|---|---|---|---|
| `h0_mean_death` | **−0.82** | −0.76 | **+0.80** |
| `h1_mean_birth` | −0.53 | −0.58 | +0.55 |
| `h0_max_death` | +0.02 | +0.02 | +0.63 |
| `h0_std_death` | +0.21 | +0.12 | +0.63 |

When markets become volatile, stocks move together more, which squeezes the point cloud even after
Z-scoring. Z-scoring removes volatility's *size* but not its *footprint on the shape*.

**Finding 2: removing Z-scoring did not detectably help.**

| Comparison (mean test PR-AUC) | Difference | 90% bootstrap interval |
|---|---|---|
| Raw vs. Z-scored topology (topology alone) | +0.033 | [−0.023, +0.105] |
| Volatility + global topology vs. volatility only | +0.030 | [−0.035, +0.087] |
| Volatility + raw topology vs. volatility only | +0.015 | [−0.074, +0.119] |
| Volatility + Z-scored topology vs. volatility only | −0.021 | [−0.088, +0.047] |

Every interval includes zero, so **the Z-scoring hypothesis is not supported** as the main reason
topology failed. The point estimates do lean the same way (keeping the volatility scale helps slightly,
positive in 67–85% of resamples), and volatility + global topology reached the highest ROC-AUC of any
model (0.703), mostly from the 2025 fold. That is suggestive but not detectable.

**Most likely explanation:** topology's information **largely overlaps with volatility**, and any extra
value is **too small to detect** with this data. With three test years and about 47 stress samples, the
90% intervals are roughly ±0.06–0.10 PR-AUC wide, so smaller real effects cannot be told apart from noise.
Small 30-point clouds and few independent stress episodes add to this.

## Observations Along the Way
- **Topology finds real events.** In the first window (ending 2021-02-17), the most topologically isolated
  day was **2021-01-27** (the GameStop short squeeze); its isolation distance (4.485) matches the window's
  largest H0 death exactly. Second was **2021-01-06**, a sector-rotation day after the Georgia Senate runoffs
  (banks up, tech down).
- **Graphs reflect the economy.** The strongest edges were JPM–GS (0.90) and XOM–CVX (0.85), followed by
  a banks–energy cluster (≈0.57), consistent with the early-2021 "reflation trade".
- **Graphs change daily.** Moving the window forward one trading day changed the edge count from 42 to 34.
- **Stocks without a sector twin get isolated.** UNH (164 windows), WMT (135) and JNJ (80) were most often
  left with no edges; JPM, GS, XOM and CVX never were.
- **Labels capture real stress.** The most turbulent upcoming weeks all followed the **April 2025 tariff
  announcements**.

## Key Design Decisions
- **Per-dimension landscape grids** (H0 on [0, 10], H1 on [0.5, 6.0]), with a coverage check confirming no
  feature falls outside either grid across all windows.
- **Graph-level topology:** stored once per graph instead of being copied onto every node.
- **Non-redundant node features:** a 5-day return replaced a 30-day mean return (which equals the cumulative return ÷ 30).
- **Correlation threshold |ρ| ≥ 0.3**, chosen after testing 0.2–0.6 across all windows (42% average density;
  isolated stocks in 33% of windows). With 30 observations, |ρ| ≈ 0.36 is needed for 5% significance.
- **Offline feature engineering:** topology is computed once and saved, so training never reruns `ripser`.
- **Seed-aware verdicts:** a model only "beats" a baseline if it does so in every seed.

## Known Limitations
- Only 10 stocks; stocks without a sector peer (e.g. UNH) are often isolated in the graph.
- Few independent stress episodes; overlapping windows make the effective sample size much smaller than the sample count.
- The 2024 test year contains only 4 stress samples.
- Validation periods can differ sharply from training (e.g. 61.9% stress in the 2022 validation block),
  which distorts early stopping and alarm thresholds.
- Hyperparameters (window size, correlation threshold, model size, alarm percentile, 50% exposure) were not
  tuned. This was deliberate, to avoid fitting the backtest, but other settings could behave differently.
- About a dozen portfolio strategies were compared, so a single strong result could partly be luck; the
  schedule shifts and the second period are the guard against this.
- Backtests ignore taxes, market impact and borrowing; cash earns a flat rate.

## Possible Next Steps
- **More data for statistical power:** a longer history (e.g. from 2000, covering 2008 and 2020) and more
  stocks, so that small effects like the faint gain from scale-preserving topology can be tested properly.
- **A target topology should suit better**, such as a forward jump in average correlation (stocks suddenly moving together).
- **A larger universe** (e.g. 50+ stocks) for richer graphs and point clouds, and longer history with more stress episodes.
- **Volatility-targeting** (scaling exposure smoothly with recent volatility) as a continuous version of the alarm.

## Project Structure
```
topo-quant-capstone/
├── data/        # generated data (not tracked; rebuilt by scripts)
├── models/      # model and loss definitions (tgnn.py, losses.py)
├── notebooks/   # exploratory analysis
├── results/     # experiment outputs (CSV) and figures (PNG)
├── scripts/     # pipeline, evaluation and experiment scripts
└── requirements.txt
```

## Setup
```bash
git clone https://github.com/maggieha1/topo-quant-capstone.git
cd topo-quant-capstone
python -m venv venv
source venv/bin/activate        # Windows Git Bash: source venv/Scripts/activate
pip install -r requirements.txt
```

## Reproduce
Run from the project root:
```bash
python scripts/data_loader.py            # prices → data/sp500_log_returns.csv
python scripts/build_topo_dataset.py     # 300-number landscapes → data/topo_features.pt
python scripts/build_topo_summary.py     # 8 topology statistics → data/topo_summary.pt

# GNN comparison (several minutes per training run)
python scripts/run_walk_forward.py --topo landscape summary --ablation --seeds 42 1 2

# Focal loss vs. class-weighted BCE
python scripts/run_walk_forward.py --topo summary --loss bce focal --seeds 42 1 2

# Topology value test (under a minute)
python scripts/topo_value_test.py

# Z-scoring hypothesis test (about two minutes)
python scripts/build_topo_variants.py
python scripts/topo_zscore_test.py

# Portfolios
python scripts/make_predictions.py                                   # out-of-sample forecasts (~25 min)
python scripts/run_backtests.py --offsets 0 1 2 3 4 --cash-rate 0.045
python scripts/run_backtests.py --start 2021-09-01 --end 2022-12-31 --offsets 0 1 2 3 4 --cash-rate 0.02
python scripts/plot_results.py                                       # final figures (~1 min)
```
