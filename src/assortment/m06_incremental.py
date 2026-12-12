"""Module 06: transfer matrix and incremental SKU contribution.

For each store, at its CURRENT planogram and regular prices:

  T(i -> j) = [P_j(A minus i) - P_j(A)] / P_i(A)       share of i's volume j picks up
  walk_i    = 1 - sum_j T(i -> j)                      share that leaves ALL categories

With a 3-level model the transfer decomposes into:
  within_nest_recapture    -> same category, same segment
  cross_nest_recapture     -> same category, different segment
  cross_category_recapture -> different category entirely
  walk                     -> leaves all categories (true outside option)

Incremental margin of i (what the retailer really loses by delisting it):
  no reallocation : profit(A) - profit(A minus i, facings unchanged)
  with reallocation: profit(A) - profit(A minus i, freed inches refilled greedily)

Classes:
  essential        walk rate >= threshold
  low_incremental  delisting RAISES margin once space is reallocated
  substitutable    everything else
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .nested_logit import NestedLogitModel, StoreContext, evaluate, greedy_facings


def current_planogram(panel: pd.DataFrame, model: NestedLogitModel) -> tuple[np.ndarray, np.ndarray]:
    last = panel[panel.period_start == panel.groupby("store_id").period_start.transform("max")]
    f = (last.groupby(["store_id", "sku_id"]).facings.first().unstack()
             .reindex(index=model.stores, columns=model.skus).fillna(0).to_numpy())
    return f > 0, f


def store_analysis(model: NestedLogitModel, ctx: StoreContext, listed: np.ndarray,
                   facings: np.ndarray, f_max: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    sid = ctx.store_ids[0]
    base = evaluate(model, ctx, listed, facings)
    P0, u0, gm0 = base["P"][0], base["units"][0], base["gm"][0]

    # Precompute category membership for transfer decomposition
    nests_arr = np.array(model.nests)
    if model.is_3level:
        cats_arr = np.array(model.categories)
    else:
        cats_arr = None

    T_rows, inc_rows = [], []
    for i in np.flatnonzero(listed):
        L = listed.copy(); L[i] = False
        f = facings.copy(); f[i] = 0
        no_re = evaluate(model, ctx, L, f)
        f_re = greedy_facings(model, ctx, L, f_min=1, f_max=f_max, f_start=f)
        re = evaluate(model, ctx, L, f_re)
        gain = no_re["P"][0] - P0
        T = np.where(L, gain / P0[i], 0.0)

        for j in np.flatnonzero(L):
            T_rows.append((sid, model.skus[i], model.skus[j], T[j],
                           nests_arr[i] == nests_arr[j],
                           cats_arr[i] == cats_arr[j] if cats_arr is not None else True))

        walk = 1 - T.sum()

        # Decompose transfer
        same_nest_mask = np.array([nests_arr[k] == nests_arr[i] for k in range(len(T))])
        within_nest = T[same_nest_mask & (np.arange(len(T)) != i)].sum()

        if cats_arr is not None:
            same_cat_mask = np.array([cats_arr[k] == cats_arr[i] for k in range(len(T))])
            cross_nest_same_cat = T[same_cat_mask & ~same_nest_mask].sum()
            cross_category = T[~same_cat_mask].sum()
        else:
            cross_nest_same_cat = T[~same_nest_mask].sum()
            cross_category = 0.0

        inc_rows.append(dict(
            store_id=sid, sku_id=model.skus[i], nest=nests_arr[i],
            category=cats_arr[i] if cats_arr is not None else "all",
            facings=int(facings[i]), units_wk=u0[i], gm_wk=gm0[i],
            walk_rate=walk,
            within_nest_recapture=within_nest,
            cross_nest_recapture=cross_nest_same_cat,
            cross_category_recapture=cross_category,
            incr_gm_no_realloc=base["profit"] - no_re["profit"],
            incr_gm=base["profit"] - re["profit"],
            imputed_delta=bool(model.delta.set_index(["store_id", "sku_id"]).imputed.get((sid, model.skus[i]), False)),
        ))

    T_df = pd.DataFrame(T_rows, columns=["store_id", "from_sku", "to_sku", "transfer",
                                          "same_nest", "same_category"])
    return T_df, pd.DataFrame(inc_rows)


def classify(inc: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    thr = cfg.section("incremental")["essential_walk_rate"]
    inc = inc.copy()
    inc["incr_ratio"] = inc.incr_gm / inc.gm_wk
    inc["sku_class"] = np.select([inc.walk_rate >= thr, inc.incr_gm <= 0],
                                 ["essential", "low_incremental"], "substitutable")
    return inc


def scorecard(inc: pd.DataFrame, chain_diag: pd.DataFrame | None = None) -> pd.DataFrame:
    s = inc.groupby(["sku_id", "nest", "category"], as_index=False).agg(
        n_stores=("store_id", "size"), gm_wk=("gm_wk", "sum"), incr_gm_wk=("incr_gm", "sum"),
        walk_rate=("walk_rate", "mean"),
        within_nest_recapture=("within_nest_recapture", "mean"),
        cross_nest_recapture=("cross_nest_recapture", "mean"),
        cross_category_recapture=("cross_category_recapture", "mean"),
        share_low_incremental=("sku_class", lambda c: (c == "low_incremental").mean()),
        share_essential=("sku_class", lambda c: (c == "essential").mean()))
    s["incr_ratio"] = s.incr_gm_wk / s.gm_wk
    s["rank_true_value"] = s.incr_gm_wk.rank(ascending=False).astype(int)
    if chain_diag is not None:
        s = s.merge(chain_diag[["sku_id", "rank_raw_gm", "pareto_tail"]], on="sku_id", how="left")
    return s.sort_values("incr_gm_wk", ascending=False).reset_index(drop=True)


def run(model: NestedLogitModel, ctx: StoreContext, panel: pd.DataFrame, cfg: Config,
        chain_diag: pd.DataFrame | None = None) -> dict:
    listed, fac = current_planogram(panel, model)
    f_max = cfg.section("incremental")["f_max"]
    Ts, incs = [], []
    for s_i, sid in enumerate(model.stores):
        T, inc = store_analysis(model, ctx.subset([sid]), listed[s_i], fac[s_i], f_max)
        Ts.append(T); incs.append(inc)
    inc = classify(pd.concat(incs, ignore_index=True), cfg)
    return {"transfer": pd.concat(Ts, ignore_index=True), "incremental": inc,
            "scorecard": scorecard(inc, chain_diag)}
