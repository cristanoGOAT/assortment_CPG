# Assortment pipeline

Demand transfer, true SKU value and range optimisation on synthetic Salty Snacks data
(38 SKUs x 20 stores x 52 weeks, nested logit DGP with known parameters).

## Layout

```
conf/config.yaml            paths, business assumptions, thresholds
scripts/generate_data.py    synthetic data (seed 42); truth goes to data/ground_truth/
src/assortment/
  config.py                 typed config; assumptions() is logged with every run
  io.py                     table schemas, fail-fast loading, data_version hash
  tracking.py               MLflow wrapper: lineage on every run
  m01_readiness.py          validation, panel, OOS rule, range-change events
  pipeline.py               CLI entry point
tests/                      contract and leakage tests
```

## Run

```bash
pip install -e ".[dev]"
python scripts/generate_data.py
python -m assortment.pipeline m01                      # full panel
python -m assortment.pipeline m01 --fit-until-week 17  # back-test fold A
python -m assortment.pipeline m01 --fit-until-week 35  # back-test fold B
pytest
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Rules every module follows

1. Read data only through `load_raw` and module 01 outputs.
2. Accept `fit_until_week`; call `assert_no_leakage` on anything fitted.
3. Log through `tracking.module_run`, so data version, cut-off and assumptions travel with results.
4. Never read `data/ground_truth/` outside validation code.
