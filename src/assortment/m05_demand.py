"""Module 05: structural demand model (nested logit via Berry inversion + IV).

    ln s_jst - ln s_0st = delta_js + beta*ln p + gamma*ln f + beta_promo*promo
                          + sigma * ln s_{j|n,st} + e_jst,       sigma = 1 - lambda

ln s_{j|n} is endogenous (it contains the same demand shock as the left side).
Instruments shift a SKU's within-nest share without entering its own utility:
  * ln(n_in_nest)            nest size, moves only at range changes (delists, launches)
  * n_promo_own_nest_others  rival promos in the same nest, move weekly

delta_js (store-SKU fixed effects) = SKU appeal + store taste. For store-SKU
pairs never observed (a SKU never ranged in a store) delta is imputed from an
additive SKU + store fit and FLAGGED: any decision relying on it is an
extrapolation.

Uncertainty: store-cluster bootstrap (20 clusters is too few for CRV1). Each
draw re-estimates theta; delta is recomputed in closed form given theta.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf

from .config import Config
from .nested_logit import NestedLogitModel

INSTRUMENTS = ["ln_n_in_nest", "n_promo_own_nest_others"]


def prepare(panel: pd.DataFrame, nest_map: pd.DataFrame | None = None) -> pd.DataFrame:
    d = panel.copy()
    if nest_map is not None:
        d["nest"] = d.sku_id.map(nest_map.set_index("sku_id").nest)
        d["n_in_nest"] = d.groupby(["store_id", "week", "nest"]).sku_id.transform("size")
    nest_units = d.groupby(["store_id", "week", "nest"], observed=True).units.transform("sum")
    d["s0"] = 1 - d.inside_share
    d = d[(d.units > 0) & (d.oos_suspect == 0)].copy()          # ln(0) undefined
    d["y"] = np.log(d.share) - np.log(d.s0)
    d["ln_s_within"] = np.log(d.units / nest_units.loc[d.index])
    d["ln_n_in_nest"] = np.log(d.n_in_nest)
    pn = panel.groupby(["store_id", "week", "nest"], observed=True).promo_flag.transform("sum")
    d["n_promo_own_nest_others"] = (pn.loc[d.index] - d.promo_flag)
    d["store_sku"] = d.store_id + "_" + d.sku_id
    return d


def identification(d: pd.DataFrame) -> dict:
    """Which parameters does this window identify? Space and nest size only move
    at resets, so a window inside one planogram period identifies neither."""
    within = lambda c: bool((d.groupby("store_sku")[c].nunique() > 1).any())  # noqa: E731
    return {"gamma_space": within("ln_facings"),
            "instruments": [z for z in INSTRUMENTS if within(z)]}


def _fit_iv(d: pd.DataFrame, ident: dict | None = None, gamma_prior: float | None = None):
    ident = ident or identification(d)
    if ident["gamma_space"]:
        dep, exog = "y", "ln_price + ln_facings + promo_flag"
    else:  # gamma fixed at prior: move it to the left-hand side as an offset
        d = d.assign(y_off=d.y - gamma_prior * d.ln_facings)
        dep, exog = "y_off", "ln_price + promo_flag"
    fml = f"{dep} ~ {exog} + [ln_s_within ~ " + " + ".join(ident["instruments"]) + "] | store_sku"
    fit = pf.feols(fml, data=d, vcov={"CRV1": "store_id"})
    fit._gamma_fixed = None if ident["gamma_space"] else gamma_prior
    return fit


def _theta(fit) -> dict:
    b = fit.coef()
    g = float(b["ln_facings"]) if fit._gamma_fixed is None else float(fit._gamma_fixed)
    return {"beta_price": float(b["ln_price"]), "gamma_space": g,
            "beta_promo": float(b["promo_flag"]), "sigma": float(b["ln_s_within"])}


def deltas(d: pd.DataFrame, th: dict) -> pd.DataFrame:
    """Closed-form store-SKU fixed effects given theta (mean residual).

    Also estimates sigma2, the pooled within-cell weekly residual variance
    (ANOVA-style: sum of within-cell SS / sum of within-cell df), stashed in
    .attrs for impute_full_grid's ridge-shrinkage calculation.
    """
    r = (d.y - th["beta_price"] * d.ln_price - th["gamma_space"] * d.ln_facings
         - th["beta_promo"] * d.promo_flag - th["sigma"] * d.ln_s_within)
    g = (d.assign(r=r).groupby(["store_id", "sku_id"], as_index=False)
          .agg(delta=("r", "mean"), n_weeks=("r", "size"), var=("r", "var")))
    dof = (g.n_weeks - 1).clip(lower=0)
    sigma2 = float((dof * g["var"].fillna(0.0)).sum() / dof.sum()) if dof.sum() > 0 else 0.0
    out = g.drop(columns="var")
    out.attrs["sigma2"] = sigma2
    return out


def impute_full_grid(delta: pd.DataFrame, stores: list[str], skus: list[str],
                     n_iter: int = 50, delta_lambda: float | None = None) -> tuple[pd.DataFrame, dict]:
    """Ridge-shrunk store-SKU fixed effects on the full store x SKU grid.

    Observed cells are shrunk toward an n_weeks-weighted additive SKU + store
    model (the "prior"): delta_i = w_i * raw_i + (1 - w_i) * prior_i, with
    w_i = n_i / (n_i + delta_lambda) -- ridge regression of the one-way group
    mean toward that prior. delta_lambda = sigma2 / tau2 is estimated via
    empirical Bayes (method of moments) unless overridden. n_i = 0 (never
    observed) gives w_i = 0, i.e. falls back to the prior exactly, same as
    before this was unified into one formula.
    """
    if delta_lambda is not None and delta_lambda < 0:
        raise ValueError(f"delta_ridge_lambda must be >= 0, got {delta_lambda}")
    obs = delta.set_index(["store_id", "sku_id"]).delta
    n = delta.set_index(["store_id", "sku_id"]).n_weeks.astype(float)

    def wmean(x: pd.Series, level: str) -> pd.Series:
        return (x * n).groupby(level=level).sum() / n.groupby(level=level).sum()

    a = wmean(obs, "sku_id")
    b = pd.Series(0.0, index=stores)
    for _ in range(n_iter):
        b = wmean(obs - a.reindex(obs.index.get_level_values("sku_id")).to_numpy(), "store_id") \
            .reindex(stores).fillna(0)
        a = wmean(obs - b.reindex(obs.index.get_level_values("store_id")).to_numpy(), "sku_id")

    prior = pd.Series(a.reindex(obs.index.get_level_values("sku_id")).to_numpy()
                      + b.reindex(obs.index.get_level_values("store_id")).to_numpy(), index=obs.index)

    sigma2 = delta.attrs.get("sigma2", 0.0)
    e = obs - prior
    tau2 = max(0.0, float((e ** 2).mean() - (sigma2 / n).mean()))
    if delta_lambda is not None:
        lam_used = delta_lambda
    elif tau2 > 0:
        lam_used = sigma2 / tau2
    else:
        lam_used = float("inf")  # no signal detectable above noise: shrink fully to the prior

    weight = pd.Series(0.0, index=obs.index) if not np.isfinite(lam_used) else n / (n + lam_used)
    shrunk = weight * obs + (1 - weight) * prior

    cell = delta[["store_id", "sku_id", "n_weeks"]].copy()
    cell["delta"] = shrunk.to_numpy()
    cell["shrinkage_weight"] = weight.to_numpy()

    grid = pd.MultiIndex.from_product([stores, skus], names=["store_id", "sku_id"]).to_frame(index=False)
    grid = grid.merge(cell, how="left")
    grid["imputed"] = grid.delta.isna()
    fill = grid.sku_id.map(a).fillna(a.mean()) + grid.store_id.map(b)
    grid["delta"] = grid.delta.fillna(fill)
    grid["n_weeks"] = grid.n_weeks.fillna(0)
    grid["shrinkage_weight"] = grid.shrinkage_weight.fillna(0.0)

    diagnostics = {"lambda": lam_used, "sigma2": sigma2, "tau2": tau2,
                   "mean_shrinkage_weight": float(weight.mean()) if len(weight) else 0.0,
                   "frac_imputed": float(grid.imputed.mean())}
    return grid, diagnostics


def build_model(d: pd.DataFrame, th: dict, product: pd.DataFrame, stores: list[str],
                nest_of: pd.Series, meta: dict | None = None,
                delta_lambda: float | None = None) -> NestedLogitModel:
    skus = product.sku_id.tolist()
    grid, shrink_diag = impute_full_grid(deltas(d, th), stores, skus, delta_lambda=delta_lambda)
    meta = {**(meta or {}), "delta_shrinkage": shrink_diag}
    return NestedLogitModel(beta_price=th["beta_price"], gamma_space=th["gamma_space"],
                            beta_promo=th["beta_promo"], lam=1 - th["sigma"], skus=skus,
                            nests=[str(nest_of[s]) for s in skus], delta=grid, meta=meta)


def bootstrap(d: pd.DataFrame, B: int, seed: int, ident: dict | None = None,
              gamma_prior: float | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    stores = d.store_id.unique()
    by_store = {s: g for s, g in d.groupby("store_id")}
    draws = []
    for b in range(B):
        pick = rng.choice(stores, len(stores), replace=True)
        bd = pd.concat([by_store[s].assign(store_id=f"{s}#{k}", store_sku=lambda x, k=k: x.store_sku + f"#{k}")
                        for k, s in enumerate(pick)], ignore_index=True)
        try:
            draws.append({"draw": b, **_theta(_fit_iv(bd, ident, gamma_prior))})
        except Exception:  # degenerate resample; skip
            continue
    return pd.DataFrame(draws)


def first_stage(d: pd.DataFrame, ident: dict) -> dict:
    Z = ident["instruments"]
    exog = "ln_price + ln_facings + promo_flag" if ident["gamma_space"] else "ln_price + promo_flag"
    fs = pf.feols("ln_s_within ~ " + " + ".join(Z) + f" + {exog} | store_sku",
                  data=d, vcov={"CRV1": "store_id"})
    # cluster-robust Wald F on the excluded instruments
    idx = [fs._coefnames.index(z) for z in Z]
    b = fs.coef().to_numpy()[idx]
    V = fs._vcov[np.ix_(idx, idx)]
    F = float(b @ np.linalg.solve(V, b) / len(idx))
    return {"first_stage_F": F, **{f"fs_t_{z}": float(fs.tidy().loc[z, "t value"]) for z in Z}}


def fit_mnl(d: pd.DataFrame, ident: dict | None = None, gamma_prior: float | None = None) -> dict:
    """Benchmark: plain MNL (sigma = 0, IIA). Used in module 08."""
    ident = ident or identification(d)
    if ident["gamma_space"]:
        f = pf.feols("y ~ ln_price + ln_facings + promo_flag | store_sku", data=d,
                     vcov={"CRV1": "store_id"})
        g = float(f.coef()["ln_facings"])
    else:
        f = pf.feols("y_off ~ ln_price + promo_flag | store_sku",
                     data=d.assign(y_off=d.y - gamma_prior * d.ln_facings), vcov={"CRV1": "store_id"})
        g = gamma_prior
    b = f.coef()
    return {"beta_price": float(b["ln_price"]), "gamma_space": g,
            "beta_promo": float(b["promo_flag"]), "sigma": 0.0}


def run(panel: pd.DataFrame, product: pd.DataFrame, store: pd.DataFrame, cfg: Config,
        nest_map: pd.DataFrame | None = None, n_bootstrap: int | None = None) -> dict:
    d = prepare(panel, nest_map)
    ident = identification(d)
    g0 = cfg.section("demand")["gamma_space_prior"]
    if not ident["instruments"]:
        raise ValueError("no instrument varies in this window: sigma is not identified")
    fit = _fit_iv(d, ident, g0)
    th = _theta(fit)
    stores = store.store_id.tolist()
    nest_of = (nest_map.set_index("sku_id").nest if nest_map is not None
               else product.set_index("sku_id").segment.astype(str))
    delta_lambda = cfg.section("demand").get("delta_ridge_lambda")
    model = build_model(d, th, product, stores, nest_of,
                        meta={"estimator": "berry_iv", "instruments": ident["instruments"],
                              "gamma_identified": ident["gamma_space"],
                              "fit_until_week": int(panel.week.max())},
                        delta_lambda=delta_lambda)
    se = fit.tidy()["Std. Error"].rename({"ln_s_within": "sigma", "ln_price": "beta_price",
                                          "ln_facings": "gamma_space", "promo_flag": "beta_promo"})
    B = cfg.section("demand")["n_bootstrap"] if n_bootstrap is None else n_bootstrap
    draws = bootstrap(d, B, cfg.section("demand")["seed"], ident, g0) if B > 0 else pd.DataFrame()
    mnl_th = fit_mnl(d, ident, g0)
    mnl = build_model(d, mnl_th, product, stores, nest_of, meta={"estimator": "mnl_benchmark"},
                      delta_lambda=delta_lambda)
    return {"theta": th, "se_crv1": se.to_dict(), "draws": draws, "model": model,
            "mnl_model": mnl, "first_stage": first_stage(d, ident), "data": d,
            "identification": ident}


def model_from_draw(base: NestedLogitModel, d: pd.DataFrame, draw: dict, product, stores,
                    nest_of, delta_lambda: float | None = None) -> NestedLogitModel:
    th = {k: draw[k] for k in ["beta_price", "gamma_space", "beta_promo", "sigma"]}
    return build_model(d, th, product, stores, nest_of, meta={"draw": int(draw["draw"])},
                       delta_lambda=delta_lambda)


# --------------------------------------------------------------------------
# MLflow pyfunc wrapper: lets the demand model be registered and served
# --------------------------------------------------------------------------
try:
    import mlflow.pyfunc

    class DemandModelPyfunc(mlflow.pyfunc.PythonModel):
        """predict(df) with columns store_id, week, sku_id, price, facings,
        promo_flag, market_size -> expected units per row. Rows sharing
        (store_id, week) form one choice set."""

        def load_context(self, context):
            self.model = NestedLogitModel.load(Path(context.artifacts["model_dir"]))

        def predict(self, context, model_input, params=None):
            from .nested_logit import panel_probs
            return panel_probs(self.model, model_input).units_hat.to_numpy()
except ImportError:  # pragma: no cover
    DemandModelPyfunc = None
