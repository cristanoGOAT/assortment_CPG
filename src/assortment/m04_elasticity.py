"""Module 04: elasticity specification ladder.

Each spec states its ESTIMAND. Different fixed-effect sets estimate different
things; comparing a coefficient with the wrong truth is a classic error.

  spec                       estimator  FE                              estimand
  1 pooled                   log-OLS    none                            (confounded)
  2 sku_store_fe             log-OLS    store-SKU                       (confounded by store-week)
  3 twfe_ols                 log-OLS    store-SKU + store-week          share-weighted (equal wts)
  4 twfe_ppml                PPML       store-SKU + store-week          share-weighted (units wts)
  5 threeway_ppml            PPML       store-SKU + store-nest-week     within-nest = coef / lambda
  6 twfe_iv_hausman          log-IV     store-SKU + store-week          share-weighted; price
                                                                        instrumented by same SKU's
                                                                        price in other stores
  7 twfe_ppml_by_format      PPML       as 4, price x format            heterogeneity test (~0 here)
  8 ppml_competitor_promo    PPML       store-SKU + chain-week          nest-structure test: promos of
                                                                        own-nest rivals should hurt
                                                                        more than other-nest promos

Inference: clustered by store. With 20 clusters CRV1 is optimistic; module 05
bootstraps over stores for the parameters that matter downstream.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyfixest as pf

from .config import Config

CORE = ["ln_price", "ln_facings", "promo_flag"]


def prepare(panel: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    d = panel.copy()
    if cfg.section("elasticity").get("exclude_oos_suspect", True):
        d = d[d.oos_suspect == 0]
    d["store_sku"] = d.store_id + "_" + d.sku_id
    d["store_week"] = d.store_id + "_" + d.week.astype(str)
    d["store_nest_week"] = d.store_week + "_" + d.nest.astype(str)
    d["ln_units"] = np.log(d.units.where(d.units > 0))
    # Hausman IV: mean ln price of the same SKU in OTHER stores that week
    g = d.groupby(["sku_id", "week"]).ln_price
    s, n = g.transform("sum"), g.transform("size")
    d["hausman_iv"] = np.where(n > 1, (s - d.ln_price) / (n - 1).clip(lower=1), np.nan)
    # Competitive promo pressure: number of OTHER SKUs on promo in own nest / other nests.
    # (A price index of other nests is useless with store-week FE: within a store-week it
    # can only move through the own nest's prices, so it mechanically picks up own effects.)
    pn = d.groupby(["store_id", "week", "nest"], observed=True).promo_flag.transform("sum")
    ps = d.groupby(["store_id", "week"]).promo_flag.transform("sum")
    d["n_promo_own_nest_others"] = pn - d.promo_flag
    d["n_promo_other_nests"] = ps - pn
    d["ln_market_size"] = np.log(d.market_size)
    d["chain_week"] = d.week.astype(str)
    return d


SPECS = {
    "1_pooled":               ("feols",  "ln_units ~ ln_price + ln_facings + promo_flag", None),
    "2_sku_store_fe":         ("feols",  "ln_units ~ ln_price + ln_facings + promo_flag | store_sku", None),
    "3_twfe_ols":             ("feols",  "ln_units ~ ln_price + ln_facings + promo_flag | store_sku + store_week", "share_weighted_equal"),
    "4_twfe_ppml":            ("fepois", "units ~ ln_price + ln_facings + promo_flag | store_sku + store_week", "share_weighted"),
    "5_threeway_ppml":        ("fepois", "units ~ ln_price + ln_facings + promo_flag | store_sku + store_nest_week", "within_nest"),
    "6_twfe_iv_hausman":      ("feols",  "ln_units ~ ln_facings + promo_flag + [ln_price ~ hausman_iv] | store_sku + store_week", "share_weighted_equal"),
    "7_twfe_ppml_by_format":  ("fepois", "units ~ i(format, ln_price, ref='Super') + ln_price + ln_facings + promo_flag | store_sku + store_week", "share_weighted"),
    "8_ppml_competitor_promo": ("fepois", "units ~ ln_price + ln_facings + promo_flag + n_promo_own_nest_others + n_promo_other_nests + ln_market_size | store_sku + chain_week", "share_weighted"),
}


def fit_spec(d: pd.DataFrame, name: str):
    est, fml, _ = SPECS[name]
    data = d.dropna(subset=["hausman_iv"]) if "hausman" in name else d
    fn = pf.feols if est == "feols" else pf.fepois
    return fn(fml, data=data, vcov={"CRV1": "store_id"})


def tidy(fit, name: str) -> pd.DataFrame:
    t = fit.tidy().reset_index().rename(columns={"Coefficient": "term", "Estimate": "coef",
                                                 "Std. Error": "se"})
    t["spec"] = name
    t["n_obs"] = fit._N
    return t[["spec", "term", "coef", "se", "n_obs"]]


def first_stage_f(d: pd.DataFrame) -> float:
    fs = pf.feols("ln_price ~ hausman_iv + ln_facings + promo_flag | store_sku + store_week",
                  data=d.dropna(subset=["hausman_iv", "ln_units"]), vcov={"CRV1": "store_id"})
    t = fs.tidy().loc["hausman_iv", "t value"]
    return float(t ** 2)


def run(panel: pd.DataFrame, cfg: Config, specs: list[str] | None = None) -> dict:
    d = prepare(panel, cfg)
    names = specs or list(SPECS)
    fits = {n: fit_spec(d, n) for n in names}
    table = pd.concat([tidy(f, n) for n, f in fits.items()], ignore_index=True)
    F = first_stage_f(d) if "6_twfe_iv_hausman" in names else None
    if F is not None and F < 10:
        # weak instrument: IV estimates are uninformative and must not be compared
        table.loc[table.spec == "6_twfe_iv_hausman", "flag"] = f"weak_iv_F={F:.2f}"
    diag = {"hausman_first_stage_F": F,
            "n_zero_dropped_by_log_models": int((d.units == 0).sum()),
            "n_oos_excluded": int((panel.oos_suspect == 1).sum())}
    return {"table": table, "fits": fits, "diagnostics": diag}


def add_truth(table: pd.DataFrame, estimands: dict) -> pd.DataFrame:
    t = table.copy()
    t["estimand"] = t.spec.map({k: v[2] for k, v in SPECS.items()})
    if "flag" in t:
        t.loc[t.flag.notna(), "estimand"] = None
    t["truth"] = [estimands.get(e, {}).get(term, np.nan) if isinstance(e, str) else np.nan
                  for e, term in zip(t.estimand, t.term)]
    t["bias"] = t.coef - t.truth
    return t
