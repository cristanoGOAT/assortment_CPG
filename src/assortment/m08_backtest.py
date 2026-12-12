"""Module 08: rolling-origin back-test of demand transfer.

For each fold w (fit on weeks <= w, evaluate the reset at w + 1):
  1. Re-run 01, 04 (spec 4 only) and 05 on the fit window. Nothing from the
     evaluation window touches a fitted quantity.
  2. Unit of evaluation: a "clean" store-nest group = a store x nest where >= 1
     SKU was delisted at the reset and NOTHING was added to that nest.
  3. Three numbers per group, all "within-nest recapture rate"
     (share of the delisted volume picked up by continuing SKUs of the same nest):
       predicted   demand model, at post-period regular conditions
       measured    DiD: continuing SKUs in treated stores vs the same SKUs in
                   control stores (no delist/add in that nest), adjusted for
                   facing, price, promo and footfall changes with 04 elasticities
       truth       true model (synthetic only): separates model error from
                   back-test measurement error
  4. Benchmarks: plain MNL (IIA), fixed 70% rule (share-proportional),
     naive before/after (no controls).
  5. Metrics: signed bias, MAE, rank correlation; bootstrap CIs over stores;
     minimum detectable bias of the DiD design (power).
  6. Conditional category forecast: predicted vs actual post-period units given
     realised prices, promos, facings and footfall (WAPE).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import m01_readiness as m01
from . import m04_elasticity as m04
from . import m05_demand as m05
from .config import Config
from .io import RawTables
from .nested_logit import NestedLogitModel, nl_probs, panel_probs


def _period_stats(panel: pd.DataFrame, weeks: tuple[int, int]) -> pd.DataFrame:
    p = panel[(panel.week >= weeks[0]) & (panel.week <= weeks[1])]
    return p.groupby(["store_id", "sku_id"], as_index=False).agg(
        units=("units", "mean"), ln_facings=("ln_facings", "first"), ln_price=("ln_price", "mean"),
        promo=("promo_flag", "mean"), footfall=("footfall", "mean"), market_size=("market_size", "mean"))


def _model_recapture(model: NestedLogitModel, ctx_price: np.ndarray, store_idx: int, M: float,
                     post_listed: np.ndarray, post_fac: np.ndarray, delisted: np.ndarray,
                     pre_fac: np.ndarray, nest_mask: np.ndarray) -> tuple[float, float]:
    """(within-nest recapture, total recapture) of the delisted set at post conditions."""
    sid = model.stores[store_idx]
    L1 = post_listed.copy()
    L0 = post_listed | delisted
    f0 = np.where(delisted, pre_fac, post_fac)
    price = ctx_price[None, :]
    promo = np.zeros((1, len(model.skus)))
    P1, *_ = model.probs([sid], price, np.maximum(f0, 1)[None], promo, L1[None])
    P0, *_ = model.probs([sid], price, np.maximum(f0, 1)[None], promo, L0[None])
    lost = P0[0, delisted].sum()
    gain = P1[0] - P0[0]
    cont = L1 & ~delisted
    return float(gain[cont & nest_mask].sum() / lost), float(gain[cont].sum() / lost)


def evaluate_fold(raw: RawTables, panel_full: pd.DataFrame, cfg: Config, w: int,
                  true_model: NestedLogitModel | None = None) -> dict:
    r = w + 1
    panel_fit = m01.build_panel(raw, cfg, w)
    m01.assert_no_leakage(panel_fit, w)
    events = m01.build_range_events(raw, panel_fit, w)
    ev = events[events.reset_week == r]
    pre_start = int(ev.pre_period_start.iloc[0])
    post_end = int(raw.planogram[raw.planogram.week_from == r].week_to.max())

    # --- fitted on the fit window only ---------------------------------------
    el = m04.run(panel_fit, cfg, ["3_hme_nest_slope"])["table"].set_index("term").coef
    if "ln_facings" not in el:  # not identified in this window: documented prior, flagged
        el["ln_facings"] = cfg.section("demand")["space_elasticity_prior"]
    dm = m05.run(panel_fit, raw.product, raw.store, cfg, n_bootstrap=0)
    models = {"nested_logit": dm["model"], "mnl": dm["mnl_model"]}
    if true_model is not None:
        models["truth"] = true_model

    # --- outcome data (allowed: this is the evaluation) ----------------------
    pre = _period_stats(panel_full, (pre_start, w))
    post = _period_stats(panel_full, (r, post_end))
    st = pre.merge(post, on=["store_id", "sku_id"], suffixes=("_pre", "_post"))
    prod_idx = raw.product.set_index("sku_id")
    if "category" in raw.product.columns and raw.product["category"].nunique() > 1:
        st["nest"] = st.sku_id.map(prod_idx.category.astype(str) + "|" + prod_idx.segment.astype(str))
    else:
        st["nest"] = st.sku_id.map(prod_idx.segment.astype(str))
    st["adj"] = (st.footfall_post / st.footfall_pre) * np.exp(
        el["ln_facings"] * (st.ln_facings_post - st.ln_facings_pre)
        + el["ln_price"] * (st.ln_price_post - st.ln_price_pre)
        + el["promo_flag"] * (st.promo_post - st.promo_pre))
    st["growth_adj"] = (st.units_post / st.units_pre) / st.adj

    if "category" in ev.columns and ev["category"].nunique() > 1:
        ev = ev.assign(nest=ev.category.astype(str) + "|" + ev.segment.astype(str))
    else:
        ev = ev.assign(nest=ev.segment.astype(str))
    dl = ev[ev.event_type == "delist"].groupby(["store_id", "nest"])
    added = ev[ev.event_type.isin(["list", "launch", "relist"])].groupby(["store_id", "nest"]).size()
    touched = set(dl.groups) | set(added.index)

    m = dm["model"]
    sku_ix, nests_arr = m.sku_idx, np.array(m.nests)
    pr = raw.product.set_index("sku_id").loc[m.skus]
    st_info = raw.store.set_index("store_id")
    pog = raw.planogram
    fac_post = pog[pog.week_from == r].pivot(index="store_id", columns="sku_id", values="facings")
    fac_pre = pog[pog.week_from == pre_start].pivot(index="store_id", columns="sku_id", values="facings")
    fac_post = fac_post.reindex(index=m.stores, columns=m.skus).fillna(0).to_numpy()
    fac_pre = fac_pre.reindex(index=m.stores, columns=m.skus).fillna(0).to_numpy()

    rows = []
    for (sid, nest), g in dl:
        if (sid, nest) in added.index:
            continue  # not clean: additions in the same nest confound transfer
        s_i = m.store_idx[sid]
        delisted = np.isin(m.skus, g.sku_id.tolist())
        nest_mask = nests_arr == nest
        post_listed = fac_post[s_i] > 0
        M_post = post[post.store_id == sid].market_size.iloc[0]
        price = st_info.loc[sid, "price_index"] * pr.base_price.to_numpy()

        rec = {}
        for name, mod in models.items():
            rec[name] = _model_recapture(mod, price, s_i, M_post, post_listed, fac_post[s_i],
                                         delisted, fac_pre[s_i], nest_mask)

        # --- measured: DiD on continuing same-nest SKUs -----------------------
        cont = st[(st.store_id == sid) & (st.nest == nest) & ~st.sku_id.isin(g.sku_id)]
        gains, covered = 0.0, 0
        for c in cont.itertuples():
            ctrl = st[(st.sku_id == c.sku_id) & (st.store_id != sid)
                      & ~st.store_id.apply(lambda x: (x, nest) in touched)]
            if len(ctrl) == 0:
                continue
            cf = c.units_pre * c.adj * float(np.median(ctrl.growth_adj))
            gains += c.units_post - cf
            covered += 1
        ff_ratio = cont.footfall_post.mean() / cont.footfall_pre.mean() if len(cont) else np.nan
        base = g.pre_units_wk.sum() * ff_ratio
        naive = ((cont.units_post.sum() - cont.units_pre.sum()) / g.pre_units_wk.sum()) if len(cont) else np.nan

        # fixed rule: 70% recaptured, spread in proportion to pre-period share
        st_pre = pre[pre.store_id == sid]
        inside = st_pre[~st_pre.sku_id.isin(g.sku_id)]
        nest_share = inside[inside.sku_id.map(lambda x: nests_arr[sku_ix[x]] == nest)].units.sum() / inside.units.sum()
        fixed = cfg.section("backtest")["fixed_rule_recapture"] * nest_share

        rows.append({"fold": w, "reset_week": r, "store_id": sid, "nest": nest,
                     "n_delisted": int(delisted.sum()), "delisted_units_wk": float(g.pre_units_wk.sum()),
                     "n_continuing": int(len(cont)), "n_with_controls": covered,
                     "measured_did": gains / base if covered else np.nan,
                     "naive_before_after": naive, "fixed_rule": fixed,
                     **{f"pred_{k}": v[0] for k, v in rec.items()},
                     **{f"pred_total_{k}": v[1] for k, v in rec.items()}})
    groups = pd.DataFrame(rows)

    # --- conditional category forecast (realised post conditions) -----------
    post_rows = panel_full[(panel_full.week >= r) & (panel_full.week <= post_end)]
    fc = panel_probs(dm["model"], post_rows)
    cat = fc.groupby("store_id").agg(actual=("units", "sum"), pred=("units_hat", "sum"))
    wape = float((cat.actual - cat.pred).abs().sum() / cat.actual.sum())
    bias = float((cat.pred.sum() - cat.actual.sum()) / cat.actual.sum())

    return {"groups": groups, "theta": dm["theta"], "category_wape": wape, "category_bias": bias,
            "gamma_identified": dm["identification"]["gamma_space"],
            "instruments": ",".join(dm["identification"]["instruments"]),
            "n_groups_total": int(len(dl)), "n_groups_clean": int(len(groups))}


def _boot_mean_ci(df: pd.DataFrame, col: str, B: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    stores = df.store_id.unique()
    by = {s: g[col].dropna().to_numpy() for s, g in df.groupby("store_id")}
    means = []
    for _ in range(B):
        pick = rng.choice(stores, len(stores), replace=True)
        vals = np.concatenate([by[s] for s in pick])
        if len(vals):
            means.append(vals.mean())
    return float(np.quantile(means, 0.05)), float(np.quantile(means, 0.95))


def metrics(groups: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    B = cfg.section("backtest")["n_bootstrap"]
    g = groups.dropna(subset=["measured_did"]).copy()
    methods = [c for c in ["pred_nested_logit", "pred_mnl", "fixed_rule", "naive_before_after"] if c in g]
    refs = ["measured_did"] + (["pred_truth"] if "pred_truth" in g else [])
    rows = []
    for ref in refs:
        for mth in methods + (["measured_did"] if ref == "pred_truth" else []):
            err = (g[mth] - g[ref]).rename("err")
            e = g.assign(err=err)
            lo, hi = _boot_mean_ci(e, "err", B, 0)
            rows.append({"method": mth, "vs": ref, "n": int(err.notna().sum()),
                         "mean_bias": float(err.mean()), "bias_ci90_lo": lo, "bias_ci90_hi": hi,
                         "mae": float(err.abs().mean()),
                         "spearman": float(spearmanr(g[mth], g[ref], nan_policy="omit").statistic)})
    out = pd.DataFrame(rows)
    # power: the DiD design cannot detect biases smaller than ~2.5 x SE of its own mean
    if "pred_truth" in g:
        se = (g.measured_did - g.pred_truth).std() / np.sqrt(len(g))
        out.attrs["min_detectable_bias"] = float(2.5 * se)
    return out


def run(raw: RawTables, panel_full: pd.DataFrame, cfg: Config,
        true_model: NestedLogitModel | None = None) -> dict:
    folds = [evaluate_fold(raw, panel_full, cfg, w, true_model)
             for w in cfg.section("backtest")["folds"]]
    groups = pd.concat([f["groups"] for f in folds], ignore_index=True)
    met = metrics(groups, cfg)
    fold_tbl = pd.DataFrame([{"fold": w, **{f"theta_{k}": v for k, v in f["theta"].items()},
                              "gamma_identified": f["gamma_identified"], "instruments": f["instruments"],
                              "category_wape": f["category_wape"], "category_bias": f["category_bias"],
                              "n_groups_total": f["n_groups_total"], "n_groups_clean": f["n_groups_clean"]}
                             for w, f in zip(cfg.section("backtest")["folds"], folds)])
    return {"groups": groups, "metrics": met, "folds": fold_tbl,
            "min_detectable_bias": met.attrs.get("min_detectable_bias")}
