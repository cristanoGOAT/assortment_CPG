"""Module 02: SKU and shopper diagnostics.

Produces a CANDIDATE SHORTLIST, not a decision. The point of the module is
to show why raw rankings mislead:

  * Raw totals reward distribution: a SKU in 20 stores beats a better SKU in 9.
  * Per-store totals reward space: 8 facings sell more than 2.
  * Pareto tail != low value: a tail SKU may be the only one meeting a need
    (high walk rate). Module 06 tests that; here we only flag duplication.

Metrics per store-SKU (latest planogram period in the window):
  units_wk, gm_wk, gm_per_inch_wk, nest_share, n_duplicates (same nest + pack)
Chain level per SKU:
  distribution (share of stores listing), ROS (units per listing store-week),
  raw GM rank vs distribution- and space-adjusted rank, Pareto position.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config


def store_sku_productivity(panel: pd.DataFrame) -> pd.DataFrame:
    last = panel[panel.period_start == panel.groupby("store_id").period_start.transform("max")]
    g = last.groupby(["store_id", "sku_id"], as_index=False).agg(
        format=("format", "first"), nest=("nest", "first"), brand=("brand", "first"),
        pack_size=("pack_size", "first"), facings=("facings", "first"),
        inches=("inches", "first"), units_wk=("units", "mean"), gm_wk=("gross_margin", "mean"),
        weeks=("week", "size"))
    g["gm_per_inch_wk"] = g.gm_wk / g.inches
    g["units_per_facing_wk"] = g.units_wk / g.facings
    g["nest_share"] = g.units_wk / g.groupby(["store_id", "nest"], observed=True).units_wk.transform("sum")
    g["n_duplicates"] = g.groupby(["store_id", "nest", "pack_size"], observed=True).sku_id.transform("size") - 1
    g["gm_per_inch_pct_in_store"] = g.groupby("store_id").gm_per_inch_wk.rank(pct=True)
    return g


def chain_sku_view(panel: pd.DataFrame, n_stores: int, cfg: Config) -> pd.DataFrame:
    last = panel[panel.period_start == panel.groupby("store_id").period_start.transform("max")]
    g = last.groupby("sku_id", as_index=False).agg(
        nest=("nest", "first"), brand=("brand", "first"), pack_size=("pack_size", "first"),
        total_gm=("gross_margin", "sum"), total_units=("units", "sum"),
        store_weeks=("week", "size"), n_stores=("store_id", "nunique"),
        inch_weeks=("inches", "sum"))
    g["distribution"] = g.n_stores / n_stores
    g["ros_units"] = g.total_units / g.store_weeks          # distribution-adjusted
    g["gm_per_inch_wk"] = g.total_gm / g.inch_weeks         # distribution + space adjusted
    g = g.sort_values("total_gm", ascending=False)
    g["cum_gm_share"] = g.total_gm.cumsum() / g.total_gm.sum()
    tail = cfg.section("diagnostics")["tail_gm_share"]
    g["pareto_tail"] = (g.cum_gm_share - g.total_gm / g.total_gm.sum()) >= 1 - tail
    g["rank_raw_gm"] = g.total_gm.rank(ascending=False).astype(int)
    g["rank_gm_per_inch"] = g.gm_per_inch_wk.rank(ascending=False).astype(int)
    g["rank_shift"] = g.rank_raw_gm - g.rank_gm_per_inch    # +: raw ranking undersells it
    return g.reset_index(drop=True)


def shortlist(ss: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Delist CANDIDATES: low GM per inch within the store AND duplicated."""
    q = cfg.section("diagnostics")["low_productivity_quantile"]
    c = ss[(ss.gm_per_inch_pct_in_store <= q)].copy()
    c["reason"] = np.where(c.n_duplicates > 0, "low productivity + duplicated",
                           "low productivity, UNIQUE (check walk rate in 06)")
    return c.sort_values(["store_id", "gm_per_inch_wk"])


def run(panel: pd.DataFrame, cfg: Config) -> dict[str, pd.DataFrame]:
    ss = store_sku_productivity(panel)
    chain = chain_sku_view(panel, panel.store_id.nunique(), cfg)
    sl = shortlist(ss, cfg)
    return {"store_sku": ss, "chain": chain, "shortlist": sl}
