"""Module 05: structural demand model (nested logit via Berry inversion + IV).

2-level Berry inversion:
    ln s_jst - ln s_0st = delta_js + beta*ln p + gamma*ln f + beta_promo*promo
                          + sigma * ln s_{j|n} + e_jst

3-level Berry inversion (when categories are present):
    ln s_jst - ln s_0st = delta_js + beta*ln p + gamma*ln f + beta_promo*promo
                          + sigma_nest * ln s_{j|n} + sigma_cat * ln s_{n|c} + e_jst

    where sigma_nest = 1 - lambda_nest, sigma_cat = lambda_nest - lambda_cat
    constraint: sigma_nest >= 0, sigma_cat >= 0, sigma_nest + sigma_cat <= 1

ln s_{j|n} and ln s_{n|c} are endogenous. Instruments:
  * ln(n_in_nest)              nest size, moves only at range changes
  * n_promo_own_nest_others    rival promos in the same nest
  * ln(n_in_category)          category size (for sigma_cat)

delta_js (store-SKU fixed effects) = SKU appeal + store taste.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf

from .config import Config
from .nested_logit import NestedLogitModel

INSTRUMENTS = ["ln_n_in_nest", "n_promo_own_nest_others"]
INSTRUMENTS_3L = ["ln_n_in_nest", "n_promo_own_nest_others", "ln_n_in_cat"]


def _has_categories(panel: pd.DataFrame) -> bool:
    return "category" in panel.columns and panel["category"].nunique() > 1


def prepare(panel: pd.DataFrame, nest_map: pd.DataFrame | None = None) -> pd.DataFrame:
    d = panel.copy()
    if nest_map is not None:
        d["nest"] = d.sku_id.map(nest_map.set_index("sku_id").nest)
        d["n_in_nest"] = d.groupby(["store_id", "week", "nest"]).sku_id.transform("size")

    # Extract category from nest label if nest is "cat|seg" format
    if d["nest"].str.contains("|", regex=False).any():
        d["_cat_from_nest"] = d["nest"].str.split("|").str[0]
    elif "category" in d.columns:
        d["_cat_from_nest"] = d["category"].astype(str)
    else:
        d["_cat_from_nest"] = "all"

    nest_units = d.groupby(["store_id", "week", "nest"], observed=True).units.transform("sum")
    cat_units = d.groupby(["store_id", "week", "_cat_from_nest"], observed=True).units.transform("sum")
    d["s0"] = 1 - d.inside_share
    d = d[(d.units > 0) & (d.oos_suspect == 0)].copy()
    d["y"] = np.log(d.share) - np.log(d.s0)
    d["ln_s_within"] = np.log(d.units / nest_units.loc[d.index])
    d["ln_n_in_nest"] = np.log(d.n_in_nest)

    # 3-level: within-category share of nest
    d["ln_s_nest_in_cat"] = np.log(nest_units.loc[d.index] / cat_units.loc[d.index])

    # Instruments
    pn = panel.groupby(["store_id", "week", "nest"], observed=True).promo_flag.transform("sum")
    d["n_promo_own_nest_others"] = (pn.loc[d.index] - d.promo_flag)

    # Category-level instrument: number of SKUs in category
    d["n_in_cat"] = d.groupby(["store_id", "week", "_cat_from_nest"]).sku_id.transform("size")
    d["ln_n_in_cat"] = np.log(d.n_in_cat)

    d["store_sku"] = d.store_id + "_" + d.sku_id
    return d


def identification(d: pd.DataFrame) -> dict:
    within = lambda c: bool((d.groupby("store_sku")[c].nunique() > 1).any())  # noqa: E731
    has_cats = d["_cat_from_nest"].nunique() > 1
    instruments = [z for z in INSTRUMENTS if within(z)]
    if has_cats and within("ln_n_in_cat"):
        instruments.append("ln_n_in_cat")
    return {"gamma_space": within("ln_facings"),
            "three_level": has_cats and "ln_n_in_cat" in instruments,
            "instruments": instruments}


def _fit_iv(d: pd.DataFrame, ident: dict | None = None, gamma_prior: float | None = None):
    ident = ident or identification(d)
    if ident["gamma_space"]:
        exog = "ln_price + ln_facings + promo_flag"
    else:
        d = d.assign(y_off=d.y - gamma_prior * d.ln_facings)

    dep = "y" if ident["gamma_space"] else "y_off"
    base_exog = exog if ident["gamma_space"] else "ln_price + promo_flag"

    if ident.get("three_level"):
        # pyfixest does not support multiple endogenous variables.
        # Use control function approach: first-stage residuals as controls.
        Z = " + ".join(ident["instruments"])
        d = d.reset_index(drop=True)
        fs1 = pf.feols(f"ln_s_within ~ {Z} + {base_exog} | store_sku", data=d,
                       vcov={"CRV1": "store_id"})
        fs2 = pf.feols(f"ln_s_nest_in_cat ~ {Z} + {base_exog} | store_sku", data=d,
                       vcov={"CRV1": "store_id"})
        drop = fs1.sample_info.dropped_row_index | fs2.sample_info.dropped_row_index
        keep = sorted(set(range(len(d))) - drop)
        d = d.iloc[keep].reset_index(drop=True).copy()
        fs1 = pf.feols(f"ln_s_within ~ {Z} + {base_exog} | store_sku", data=d,
                       vcov={"CRV1": "store_id"})
        fs2 = pf.feols(f"ln_s_nest_in_cat ~ {Z} + {base_exog} | store_sku", data=d,
                       vcov={"CRV1": "store_id"})
        d["_v1"] = d.ln_s_within.values - fs1.predict()
        d["_v2"] = d.ln_s_nest_in_cat.values - fs2.predict()
        fml = (f"{dep} ~ {base_exog} + ln_s_within + ln_s_nest_in_cat"
               f" + _v1 + _v2 | store_sku")
        fit = pf.feols(fml, data=d, vcov={"CRV1": "store_id"})
    else:
        fml = (f"{dep} ~ {base_exog} + [ln_s_within ~ "
               + " + ".join(ident["instruments"]) + "] | store_sku")
        fit = pf.feols(fml, data=d, vcov={"CRV1": "store_id"})

    fit._gamma_fixed = None if ident["gamma_space"] else gamma_prior
    fit._three_level = ident.get("three_level", False)
    return fit


def _theta(fit) -> dict:
    b = fit.coef()
    g = float(b["ln_facings"]) if fit._gamma_fixed is None else float(fit._gamma_fixed)
    th = {"beta_price": float(b["ln_price"]), "gamma_space": g,
          "beta_promo": float(b["promo_flag"]), "sigma": float(b["ln_s_within"])}
    if fit._three_level and "ln_s_nest_in_cat" in b:
        th["sigma_cat"] = float(b["ln_s_nest_in_cat"])
    return th


def deltas(d: pd.DataFrame, th: dict) -> pd.DataFrame:
    r = (d.y - th["beta_price"] * d.ln_price - th["gamma_space"] * d.ln_facings
         - th["beta_promo"] * d.promo_flag - th["sigma"] * d.ln_s_within)
    if "sigma_cat" in th:
        r = r - th["sigma_cat"] * d.ln_s_nest_in_cat
    return (d.assign(r=r).groupby(["store_id", "sku_id"], as_index=False)
             .agg(delta=("r", "mean"), n_weeks=("r", "size")))


def impute_full_grid(delta: pd.DataFrame, stores: list[str], skus: list[str],
                     n_iter: int = 50) -> pd.DataFrame:
    obs = delta.set_index(["store_id", "sku_id"]).delta
    a = obs.groupby(level="sku_id").mean()
    b = pd.Series(0.0, index=stores)
    for _ in range(n_iter):
        b = (obs - a.reindex(obs.index.get_level_values("sku_id")).to_numpy()) \
            .groupby(level="store_id").mean().reindex(stores).fillna(0)
        a = (obs - b.reindex(obs.index.get_level_values("store_id")).to_numpy()) \
            .groupby(level="sku_id").mean()
    grid = pd.MultiIndex.from_product([stores, skus], names=["store_id", "sku_id"]).to_frame(index=False)
    grid = grid.merge(delta[["store_id", "sku_id", "delta"]], how="left")
    grid["imputed"] = grid.delta.isna()
    fill = grid.sku_id.map(a).fillna(a.mean()) + grid.store_id.map(b)
    grid["delta"] = grid.delta.fillna(fill)
    return grid


def build_model(d: pd.DataFrame, th: dict, product: pd.DataFrame, stores: list[str],
                nest_of: pd.Series, meta: dict | None = None) -> NestedLogitModel:
    skus = product.sku_id.tolist()
    grid = impute_full_grid(deltas(d, th), stores, skus)

    # Determine if we have category information
    has_cat = "category" in product.columns and product["category"].nunique() > 1
    nests = [str(nest_of[s]) for s in skus]

    kwargs = {}
    if has_cat and "sigma_cat" in th:
        lam_nest = 1 - th["sigma"]
        lam_cat = lam_nest - th["sigma_cat"]
        lam_cat = max(0.01, min(lam_cat, lam_nest))  # enforce constraint
        kwargs["lam_cat"] = lam_cat
        kwargs["categories"] = product.set_index("sku_id").loc[skus].category.astype(str).tolist()
    elif has_cat:
        kwargs["categories"] = product.set_index("sku_id").loc[skus].category.astype(str).tolist()

    return NestedLogitModel(
        beta_price=th["beta_price"], gamma_space=th["gamma_space"],
        beta_promo=th["beta_promo"], lam=1 - th["sigma"], skus=skus,
        nests=nests, delta=grid, meta=meta or {}, **kwargs)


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
        except Exception:
            continue
    return pd.DataFrame(draws)


def first_stage(d: pd.DataFrame, ident: dict) -> dict:
    Z = ident["instruments"]
    exog = "ln_price + ln_facings + promo_flag" if ident["gamma_space"] else "ln_price + promo_flag"
    fs = pf.feols("ln_s_within ~ " + " + ".join(Z) + f" + {exog} | store_sku",
                  data=d, vcov={"CRV1": "store_id"})
    idx = [fs._coefnames.index(z) for z in Z]
    b = fs.coef().to_numpy()[idx]
    V = fs._vcov[np.ix_(idx, idx)]
    F = float(b @ np.linalg.solve(V, b) / len(idx))
    result = {"first_stage_F": F, **{f"fs_t_{z}": float(fs.tidy().loc[z, "t value"]) for z in Z}}

    if ident.get("three_level"):
        fs2 = pf.feols("ln_s_nest_in_cat ~ " + " + ".join(Z) + f" + {exog} | store_sku",
                       data=d, vcov={"CRV1": "store_id"})
        result["first_stage_F_cat"] = float(fs2.tidy().loc[Z, "t value"].abs().max())

    return result


def fit_mnl(d: pd.DataFrame, ident: dict | None = None, gamma_prior: float | None = None) -> dict:
    """Benchmark: plain MNL (sigma = 0, IIA)."""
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
    model = build_model(d, th, product, stores, nest_of,
                        meta={"estimator": "berry_iv", "instruments": ident["instruments"],
                              "gamma_identified": ident["gamma_space"],
                              "three_level": ident.get("three_level", False),
                              "fit_until_week": int(panel.week.max())})
    se = fit.tidy()["Std. Error"].rename({"ln_s_within": "sigma", "ln_price": "beta_price",
                                          "ln_facings": "gamma_space", "promo_flag": "beta_promo",
                                          "ln_s_nest_in_cat": "sigma_cat"})
    B = cfg.section("demand")["n_bootstrap"] if n_bootstrap is None else n_bootstrap
    draws = bootstrap(d, B, cfg.section("demand")["seed"], ident, g0) if B > 0 else pd.DataFrame()
    mnl_th = fit_mnl(d, ident, g0)
    mnl = build_model(d, mnl_th, product, stores, nest_of, meta={"estimator": "mnl_benchmark"})
    return {"theta": th, "se_crv1": se.to_dict(), "draws": draws, "model": model,
            "mnl_model": mnl, "first_stage": first_stage(d, ident), "data": d,
            "identification": ident}


def model_from_draw(base: NestedLogitModel, d: pd.DataFrame, draw: dict, product, stores,
                    nest_of) -> NestedLogitModel:
    th = {k: draw[k] for k in ["beta_price", "gamma_space", "beta_promo", "sigma"]
          if k in draw}
    if "sigma_cat" in draw:
        th["sigma_cat"] = draw["sigma_cat"]
    return build_model(d, th, product, stores, nest_of, meta={"draw": int(draw["draw"])})


# --------------------------------------------------------------------------
# MLflow pyfunc wrapper
# --------------------------------------------------------------------------
try:
    import mlflow.pyfunc

    class DemandModelPyfunc(mlflow.pyfunc.PythonModel):
        def load_context(self, context):
            self.model = NestedLogitModel.load(Path(context.artifacts["model_dir"]))

        def predict(self, context, model_input, params=None):
            from .nested_logit import panel_probs
            return panel_probs(self.model, model_input).units_hat.to_numpy()
except ImportError:
    DemandModelPyfunc = None
