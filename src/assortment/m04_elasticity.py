"""Module 04: elasticity specification ladder — hierarchical mixed-effects models.

Builds up a ladder of mixed-effects models (statsmodels MixedLM) that
progressively add hierarchy, so the analyst can watch how estimates change
as the model accounts for more structure.

  spec                          random effects                       estimand
  1 pooled_re           (1 | sku_id)                                 (confounded)
  2 store_sku_re        (1 | store_sku), demeaned                    (confounded by time)
  3 hme_nest_slope      (1 + ln_price | nest), demeaned              share-weighted; nest-varying slopes
  4 hme_cat_slope       (1 + ln_price | category), demeaned          share-weighted; category-varying slopes
  5 hme_iv_control      spec 3 + Hausman control function            share-weighted; endogeneity-corrected
  6 hme_comp_promo      spec 3 + competitive promo regressors        share-weighted; nest-structure test

Time-varying confounders are absorbed by within-store-week demeaning (Mundlak-
equivalent to store-week FE). Inference: Hessian-based SEs from MixedLM.
Module 05 bootstraps over stores for the parameters that matter downstream.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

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
    g = d.groupby(["sku_id", "week"]).ln_price
    s, n = g.transform("sum"), g.transform("size")
    d["hausman_iv"] = np.where(n > 1, (s - d.ln_price) / (n - 1).clip(lower=1), np.nan)
    pn = d.groupby(["store_id", "week", "nest"], observed=True).promo_flag.transform("sum")
    ps = d.groupby(["store_id", "week"]).promo_flag.transform("sum")
    d["n_promo_own_nest_others"] = pn - d.promo_flag
    d["n_promo_other_nests"] = ps - pn
    d["ln_market_size"] = np.log(d.market_size)
    d["chain_week"] = d.week.astype(str)
    if "category" in d.columns:
        d["category_str"] = d.category.astype(str)
    else:
        d["category_str"] = "all"
    sw_mean = d.groupby("store_week")[["ln_units", "ln_price", "ln_facings", "promo_flag"]].transform("mean")
    d["ln_units_dm"] = d.ln_units - sw_mean.ln_units
    d["ln_price_dm"] = d.ln_price - sw_mean.ln_price
    d["ln_facings_dm"] = d.ln_facings - sw_mean.ln_facings
    d["promo_flag_dm"] = d.promo_flag - sw_mean.promo_flag
    return d


SPECS = {
    "1_pooled_re": (
        "mixedlm", "ln_units ~ ln_price + ln_facings + promo_flag | (1|sku_id)",
        None),
    "2_store_sku_re": (
        "mixedlm", "ln_units_dm ~ ln_price_dm + ln_facings_dm + promo_flag_dm | (1|store_sku)",
        None),
    "3_hme_nest_slope": (
        "mixedlm", "ln_units_dm ~ price + facings + promo | (1+price|nest)",
        "share_weighted_equal"),
    "4_hme_cat_slope": (
        "mixedlm", "ln_units_dm ~ price + facings + promo | (1+price|category)",
        "share_weighted_equal"),
    "5_hme_iv_control": (
        "mixedlm", "ln_units_dm ~ price + facings + promo + hausman_resid | (1+price|nest)",
        "share_weighted_equal"),
    "6_hme_comp_promo": (
        "mixedlm", "ln_units_dm ~ price + facings + promo + comp_promo | (1+price|nest)",
        "share_weighted_equal"),
}

_DM_MAP = {
    "ln_price_dm": "ln_price", "ln_facings_dm": "ln_facings",
    "promo_flag_dm": "promo_flag",
}


def _fit_1_pooled_re(d: pd.DataFrame):
    data = d.dropna(subset=["ln_units"]).copy()
    md = smf.mixedlm("ln_units ~ ln_price + ln_facings + promo_flag",
                      data, groups=data["sku_id"])
    return md.fit(reml=False, method="lbfgs")


def _fit_2_store_sku_re(d: pd.DataFrame):
    data = d.dropna(subset=["ln_units_dm"]).copy()
    md = smf.mixedlm("ln_units_dm ~ ln_price_dm + ln_facings_dm + promo_flag_dm",
                      data, groups=data["store_sku"])
    return md.fit(reml=False, method="lbfgs")


def _fit_3_hme_nest_slope(d: pd.DataFrame):
    data = d.dropna(subset=["ln_units_dm"]).copy()
    md = smf.mixedlm("ln_units_dm ~ ln_price_dm + ln_facings_dm + promo_flag_dm",
                      data, groups=data["nest"],
                      re_formula="~ln_price_dm")
    return md.fit(reml=False, method="lbfgs")


def _fit_4_hme_cat_slope(d: pd.DataFrame):
    data = d.dropna(subset=["ln_units_dm"]).copy()
    md = smf.mixedlm("ln_units_dm ~ ln_price_dm + ln_facings_dm + promo_flag_dm",
                      data, groups=data["category_str"],
                      re_formula="~ln_price_dm")
    return md.fit(reml=False, method="lbfgs")


def _fit_5_hme_iv_control(d: pd.DataFrame):
    import statsmodels.api as sm
    data = d.dropna(subset=["ln_units_dm", "hausman_iv"]).copy()
    X_fs = sm.add_constant(data[["hausman_iv", "ln_facings_dm", "promo_flag_dm"]])
    fs = sm.OLS(data["ln_price_dm"], X_fs).fit()
    data["hausman_resid"] = data["ln_price_dm"].values - fs.predict()
    md = smf.mixedlm(
        "ln_units_dm ~ ln_price_dm + ln_facings_dm + promo_flag_dm + hausman_resid",
        data, groups=data["nest"],
        re_formula="~ln_price_dm")
    fit = md.fit(reml=False, method="lbfgs")
    fit._first_stage = fs
    return fit


def _fit_6_hme_comp_promo(d: pd.DataFrame):
    data = d.dropna(subset=["ln_units_dm"]).copy()
    md = smf.mixedlm(
        "ln_units_dm ~ ln_price_dm + ln_facings_dm + promo_flag_dm"
        " + n_promo_own_nest_others + n_promo_other_nests",
        data, groups=data["nest"],
        re_formula="~ln_price_dm")
    return md.fit(reml=False, method="lbfgs")


_FITTERS = {
    "1_pooled_re": _fit_1_pooled_re,
    "2_store_sku_re": _fit_2_store_sku_re,
    "3_hme_nest_slope": _fit_3_hme_nest_slope,
    "4_hme_cat_slope": _fit_4_hme_cat_slope,
    "5_hme_iv_control": _fit_5_hme_iv_control,
    "6_hme_comp_promo": _fit_6_hme_comp_promo,
}


def fit_spec(d: pd.DataFrame, name: str):
    return _FITTERS[name](d)


def tidy(fit, name: str) -> pd.DataFrame:
    rows = []
    fe = fit.fe_params
    bse = fit.bse_fe
    for term in fe.index:
        if term == "Intercept":
            continue
        orig = _DM_MAP.get(term, term)
        rows.append({"spec": name, "term": orig, "coef": float(fe[term]),
                      "se": float(bse[term]), "n_obs": int(fit.nobs)})
    re_cov = fit.cov_re
    if re_cov is not None:
        if hasattr(re_cov, "shape") and re_cov.shape[0] >= 1:
            rows.append({"spec": name, "term": "re_intercept_var",
                          "coef": float(re_cov.iloc[0, 0]) if hasattr(re_cov, "iloc") else float(re_cov),
                          "se": np.nan, "n_obs": int(fit.nobs)})
        if hasattr(re_cov, "shape") and re_cov.shape[0] >= 2:
            rows.append({"spec": name, "term": "re_price_slope_var",
                          "coef": float(re_cov.iloc[1, 1]),
                          "se": np.nan, "n_obs": int(fit.nobs)})
            rows.append({"spec": name, "term": "re_slope_intercept_cov",
                          "coef": float(re_cov.iloc[0, 1]),
                          "se": np.nan, "n_obs": int(fit.nobs)})
    return pd.DataFrame(rows)


def first_stage_f(d: pd.DataFrame) -> float:
    data = d.dropna(subset=["ln_units_dm", "hausman_iv"]).copy()
    import statsmodels.api as sm
    X = sm.add_constant(data[["hausman_iv", "ln_facings_dm", "promo_flag_dm"]])
    fs = sm.OLS(data["ln_price_dm"], X).fit()
    return float(fs.fvalue)


def run(panel: pd.DataFrame, cfg: Config, specs: list[str] | None = None) -> dict:
    d = prepare(panel, cfg)
    names = specs or list(SPECS)
    fits = {}
    for n in names:
        try:
            fits[n] = fit_spec(d, n)
        except Exception as e:
            import logging
            logging.getLogger("assortment").warning("m04 spec %s failed: %s", n, e)
            continue
    table = pd.concat([tidy(f, n) for n, f in fits.items()], ignore_index=True)
    F = first_stage_f(d)
    if F < 10:
        table.loc[table.spec == "5_hme_iv_control", "flag"] = f"weak_iv_F={F:.2f}"
    endogeneity_pval = np.nan
    if "5_hme_iv_control" in fits:
        fit5 = fits["5_hme_iv_control"]
        if "hausman_resid" in fit5.fe_params.index:
            from scipy import stats
            t_val = fit5.fe_params["hausman_resid"] / fit5.bse_fe["hausman_resid"]
            endogeneity_pval = float(2 * stats.t.sf(abs(t_val), fit5.nobs - len(fit5.fe_params)))
    diag = {
        "hausman_first_stage_F": float(F),
        "endogeneity_test_pval": endogeneity_pval,
        "n_zero_dropped_by_log_models": int((d.units == 0).sum()),
        "n_oos_excluded": int((panel.oos_suspect == 1).sum()),
    }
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
