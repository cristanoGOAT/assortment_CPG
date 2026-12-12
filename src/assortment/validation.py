"""Ground-truth access. The ONLY module allowed to read data/ground_truth/.

Used for: estimand truth in 04, parameter recovery in 05, true transfer in
06/08, and regret-from-estimation-error in 07. On a real project this file
does not exist; everything else in the pipeline runs unchanged.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import Config
from .nested_logit import NestedLogitModel


def load_truth(cfg: Config) -> dict:
    return json.loads((cfg.paths.ground_truth / "ground_truth.json").read_text())


def true_model(cfg: Config, product: pd.DataFrame, store: pd.DataFrame) -> NestedLogitModel:
    gt = load_truth(cfg)
    rows = []
    for key, taste in gt["taste_true"].items():
        s, j = key.split("|")
        if j in gt["alpha_true"]:
            rows.append((s, j, gt["alpha_true"][j] + taste))
    delta = pd.DataFrame(rows, columns=["store_id", "sku_id", "delta"]).assign(imputed=False)
    skus = product.sku_id.tolist()

    # Build nest labels (category|segment)
    has_cat = "category" in product.columns and product["category"].nunique() > 1
    prod_idx = product.set_index("sku_id")
    if has_cat:
        nests = (prod_idx.loc[skus].category.astype(str) + "|" + prod_idx.loc[skus].segment.astype(str)).tolist()
        categories = prod_idx.loc[skus].category.astype(str).tolist()
    else:
        nests = prod_idx.loc[skus].segment.astype(str).tolist()
        categories = None

    kwargs = {}
    if has_cat and "lambda_cat" in gt:
        kwargs["lam_cat"] = gt["lambda_cat"]
        kwargs["categories"] = categories

    return NestedLogitModel(
        beta_price=gt["b_price"], gamma_space=gt["g_space"], beta_promo=gt["b_promo"],
        lam=gt["lambda_nest"], skus=skus, nests=nests,
        delta=delta, meta={"source": "ground_truth"}, **kwargs)


def true_elasticity_estimands(cfg: Config, panel_with_truth: pd.DataFrame) -> dict:
    gt = load_truth(cfg)
    lam = gt["lambda_nest"]
    factor = 1 / lam - (1 / lam - 1) * panel_with_truth.p_cond_hat - panel_with_truth.p_hat
    sw = float(np.average(factor, weights=panel_with_truth.units_hat))
    sw_eq = float(factor.mean())

    def _scale(k):
        return {"ln_price": gt["b_price"] * k, "ln_facings": gt["g_space"] * k,
                "promo_flag": gt["b_promo"] * k}

    return {
        "share_weighted": _scale(sw),
        "share_weighted_equal": _scale(sw_eq),
        "within_nest": {"ln_price": gt["b_price"] / lam, "ln_facings": gt["g_space"] / lam,
                        "promo_flag": gt["b_promo"] / lam},
        "utility": {"ln_price": gt["b_price"], "ln_facings": gt["g_space"],
                    "promo_flag": gt["b_promo"], "sigma": 1 - lam},
    }


def share_weighted_by_group(cfg: Config, panel_with_truth: pd.DataFrame, by: str) -> pd.Series:
    gt = load_truth(cfg)
    lam = gt["lambda_nest"]
    d = panel_with_truth.assign(
        f=1 / lam - (1 / lam - 1) * panel_with_truth.p_cond_hat - panel_with_truth.p_hat)
    return d.groupby(by, observed=True).apply(
        lambda g: gt["b_price"] * np.average(g.f, weights=g.units_hat)).rename("true_price_elasticity")
