"""Module 03: substitute mapping (consumer decision tree), tested on range changes.

A grouping G is a candidate nest structure. If G is right, when SKUs leave
(or join) a store, the SKUs that GAIN (or lose) most are those in the same
group. We test that with the reset natural experiments:

  dln u_js = b_same_del * share of own-group volume delisted
           + b_other_del * share of other-group volume delisted
           + b_same_add * #added in own group   + b_other_add * #added elsewhere
           + controls (dln facings, dln price, d promo share, dln footfall)
           + SKU x reset FE (chain-wide seasonality and SKU trends)

for SKUs continuing through a reset. A good grouping shows
b_same_del >> b_other_del (> 0) and b_same_add << b_other_add (< 0).
Score = t-stat of (b_same_del - b_other_del). Compare groupings: the attribute
hierarchy should beat brand, pack and a random grouping.

Every store delists something at every reset, so there are no pure
"untreated" stores; identification comes from WHICH group lost SKUs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyfixest as pf

from .config import Config


def _period_means(panel: pd.DataFrame) -> pd.DataFrame:
    return panel.groupby(["store_id", "sku_id", "period_start"], as_index=False).agg(
        units=("units", "mean"), ln_facings=("ln_facings", "first"), ln_price=("ln_price", "mean"),
        promo=("promo_flag", "mean"), footfall=("footfall", "mean"))


def continuing_changes(panel: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    pm = _period_means(panel)
    cont = events[events.event_type.isin(["unchanged", "facing_change"])]
    pre = pm.rename(columns={"period_start": "pre_period_start"})
    post = pm.rename(columns={"period_start": "reset_week"})
    d = (cont.merge(pre, on=["store_id", "sku_id", "pre_period_start"])
             .merge(post, on=["store_id", "sku_id", "reset_week"], suffixes=("_pre", "_post")))
    d = d[(d.units_pre > 0) & (d.units_post > 0)]
    d["dln_units"] = np.log(d.units_post) - np.log(d.units_pre)
    d["dln_facings"] = d.ln_facings_post - d.ln_facings_pre
    d["dln_price"] = d.ln_price_post - d.ln_price_pre
    d["d_promo"] = d.promo_post - d.promo_pre
    d["dln_footfall"] = np.log(d.footfall_post) - np.log(d.footfall_pre)
    return d


def add_grouping(product: pd.DataFrame, name: str, seed: int = 0) -> pd.Series:
    p = product.set_index("sku_id")
    if name == "segment_pack":
        return p.segment.astype(str) + "|" + p.pack_size.astype(str)
    if name == "category_segment":
        return p.category.astype(str) + "|" + p.segment.astype(str)
    if name == "random":
        rng = np.random.default_rng(seed)
        return pd.Series(rng.integers(0, p.segment.nunique(), len(p)).astype(str), index=p.index)
    return p[name].astype(str)


def test_grouping(changes: pd.DataFrame, events: pd.DataFrame, group: pd.Series) -> dict:
    """Delists enter as the SHARE OF PRE-PERIOD VOLUME removed (own group vs
    rest of store): transfer scales with volume lost, and delisted SKUs are
    small, so counts carry little signal. Adds enter as counts (no history)."""
    ev = events.assign(g=events.sku_id.map(group))
    pre_vol = ev[ev.facings_pre > 0].groupby(["store_id", "reset_week", "g"]).pre_units_wk.sum()
    tot_vol = pre_vol.groupby(level=[0, 1]).sum()
    del_vol = ev[ev.event_type == "delist"].groupby(["store_id", "reset_week", "g"]).pre_units_wk.sum()
    tot_del = del_vol.groupby(level=[0, 1]).sum()
    in_ = ev[ev.event_type.isin(["list", "launch", "relist"])].groupby(["store_id", "reset_week", "g"]).size()
    tot_in = in_.groupby(level=[0, 1]).sum()

    d = changes.assign(g=changes.sku_id.map(group))
    k = list(zip(d.store_id, d.reset_week, d.g))
    k2 = list(zip(d.store_id, d.reset_week))
    own_vol = np.array([pre_vol.get(x, np.nan) for x in k])
    all_vol = np.array([tot_vol.get(x, np.nan) for x in k2])
    own_del = np.array([del_vol.get(x, 0.0) for x in k])
    all_del = np.array([tot_del.get(x, 0.0) for x in k2])
    d["del_same"] = own_del / own_vol
    d["del_other"] = (all_del - own_del) / np.maximum(all_vol - own_vol, 1e-9)
    d["add_same"] = [in_.get(x, 0) for x in k]
    d["add_other"] = np.array([tot_in.get(x, 0) for x in k2]) - d.add_same
    d["sku_reset"] = d.sku_id + "_" + d.reset_week.astype(str)
    fit = pf.feols("dln_units ~ del_same + del_other + add_same + add_other + dln_facings"
                   " + dln_price + d_promo + dln_footfall | sku_reset",
                   data=d, vcov={"CRV1": "store_id"})
    b, V = fit.coef(), fit._vcov
    names = list(fit._coefnames)
    i, j = names.index("del_same"), names.index("del_other")
    diff = b["del_same"] - b["del_other"]
    se = float(np.sqrt(V[i, i] + V[j, j] - 2 * V[i, j]))
    return {**{f"b_{k}": float(b[k]) for k in ["del_same", "del_other", "add_same", "add_other"]},
            "diff_del": float(diff), "t_diff_del": float(diff / se), "n_obs": int(fit._N)}


def run(panel: pd.DataFrame, events: pd.DataFrame, product: pd.DataFrame, cfg: Config) -> dict:
    changes = continuing_changes(panel, events)
    rows = []
    for name in cfg.section("substitutes")["candidate_groupings"]:
        rows.append({"grouping": name, **test_grouping(changes, events, add_grouping(product, name))})
    res = pd.DataFrame(rows).sort_values("t_diff_del", ascending=False).reset_index(drop=True)
    chosen = res.grouping.iloc[0]
    # For the demand model's nest structure: when categories are present, always
    # use category_segment as the nest (the 3-level model needs within-category
    # nests). The grouping test identifies the strongest boundary (category),
    # but the model uses the full hierarchy.
    has_cat = "category" in product.columns and product["category"].nunique() > 1
    if has_cat:
        nest_choice = "category_segment"
    elif chosen not in ("random",):
        nest_choice = chosen
    else:
        nest_choice = "segment"
    nest_map = add_grouping(product, nest_choice)
    return {"tests": res, "chosen": chosen,
            "nest_map": nest_map.rename("nest").reset_index().rename(columns={"index": "sku_id"})}
