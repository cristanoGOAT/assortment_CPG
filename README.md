# Assortment pipeline

Demand transfer, true SKU value and range optimisation on synthetic Salty Snacks data
(38 SKUs x 20 stores x 52 weeks, nested logit DGP with known parameters, so every
module is checked against ground truth).

## Modules

| Module | Question | Method | Main outputs (`data/processed/<fold>/`) |
|---|---|---|---|
| `m01_readiness` | Is the data fit to model? | 13 blocking checks, 4 warnings, rule-based OOS flag, range-change event log | `panel`, `events` |
| `m02_diagnostics` | Which SKUs look weak? | Productivity per inch, distribution-adjusted ROS, Pareto, duplication | `m02_chain`, `m02_shortlist` |
| `m03_substitutes` | Which SKUs substitute? | Candidate groupings tested on reset natural experiments (volume removed per group) | `m03_tests`, `nest_map` |
| `m04_elasticity` | How do price, space, promo move sales? | 8-spec ladder (OLS to 3-way PPML, IV, interactions, competitor promo), each with a stated estimand | `m04_ladder` |
| `m05_demand` | The demand engine | Nested logit by Berry inversion + IV (nest size, rival promos), store-cluster bootstrap, ridge/empirical-Bayes shrinkage on store-SKU deltas, MLflow-registered pyfunc | `demand_model/`, `m05_draws` |
| `m06_incremental` | What does each SKU really add? | With/without simulation, with space reallocation; transfer matrix, walk rate, class | `m06_transfer`, `m06_scorecard` |
| `m07_optimise` | Best range per cluster? | k chosen by cost of clustering; greedy facings + iterated local search; robustness over draws; stability labels; frontier; regret vs truth | `m07_plans`, `m07_summary`, `m07_stability`, `m07_frontier` |
| `m08_backtest` | Would we have predicted past delists? | Rolling origin (folds 17, 35); model vs DiD vs truth; MNL, 70% rule, naive benchmarks; power | `m08_metrics`, `m08_groups` |

Shared: `nested_logit.py` (vectorised shares, analytic profit gradient, greedy facings,
model object), `validation.py` (the only reader of ground truth), `tracking.py` (MLflow lineage).

## Run

```bash
pip install -e ".[dev]"
python scripts/generate_data.py
python -m assortment.pipeline all            # ~2 min, 01 -> 08
python -m assortment.pipeline m01 --fit-until-week 17
python -m assortment.pipeline all --no-truth # as on a real project
pytest                                        # 24 tests
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Headline results (seed 42)

- **04:** pooled OLS gives space 1.16 and price +0.22; two-way FE gives 0.243 / -2.075 (truth 0.231 / -2.005);
  three-way PPML recovers the within-nest elasticity (-2.150 vs -2.167). Hausman IV is flagged weak (F = 0.49).
- **05:** beta -1.352 (-1.30), gamma 0.152 (0.15), promo 0.347 (0.35), sigma 0.402 (0.40); first-stage F = 285.
  Store-SKU delta shrinkage (ridge/empirical-Bayes, lambda auto-estimated ~1.17) pulls observed cells
  ~3% toward the SKU+store prior on average; the 26.6% of store-SKU pairs never observed still fall
  back to that prior exactly (`demand.delta_ridge_lambda` in `conf/config.yaml` overrides the penalty).
- **06:** walk rate and class agree with truth (corr 0.9998, 99.6% class agreement). Raw GM rank vs true value rank: Spearman 0.54.
- **07:** format clusters (k-means on taste costs 5-9% margin). Estimated plans capture ~100% of the true achievable uplift.
- **08:** nested logit bias vs truth 0.001; MNL -0.36, 70% rule -0.28, naive +1.36. DiD is unbiased but its
  minimum detectable bias is ~0.50, so it cannot separate the model from MNL on this data.

## Known limitations

- Fold 17 has no facing variation: gamma uses a documented prior (flagged in MLflow).
- Pack size is not a nest in the DGP, so the model lets small-pack buyers trade up freely; a margin
  objective then cuts small packs. On real data, test pack as a need state in 03.
- No units-per-facing data, so the holding-power (days-of-supply) constraint is not enforced.
- Stability "review" mixes parameter uncertainty and near-ties; both are reported separately.

## Rules every module follows

1. Read data only through `load_raw` and module 01 outputs.
2. Accept `fit_until_week`; call `assert_no_leakage` on anything fitted.
3. Log through `tracking.module_run`, so data version, cut-off and assumptions travel with results.
4. Never read `data/ground_truth/` outside `validation.py`.
