"""Module 01: data foundation and readiness.

Outputs (the contract every later module reads):
  panel   store x SKU x week, enriched: attributes, market size, margin,
          log terms, nest counts, reset period, OOS-suspect flag
  events  one row per (store, SKU, reset): delist / list / relist /
          facing_change / unchanged, with pre/post facings, nest sizes and
          pre-period sales. These are the natural experiments for 05 and 08.
  report  validation issues (errors stop the run, warnings travel with it)

Information discipline: `fit_until_week` truncates EVERYTHING computed here
(panel, flags, event pre-period stats). The back-test in 08 calls this
module once per fold, so nothing about the future can leak into a fit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from .config import Config
from .io import RawTables

Severity = Literal["error", "warning", "info"]


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
@dataclass
class Issue:
    code: str
    severity: Severity
    message: str
    n: int = 0
    sample: list[dict] = field(default_factory=list)


@dataclass
class ValidationReport:
    issues: list[Issue] = field(default_factory=list)

    def add(self, code: str, severity: Severity, message: str,
            bad: pd.DataFrame | None = None, n: int | None = None) -> None:
        n_ = n if n is not None else (0 if bad is None else len(bad))
        sample = [] if bad is None else bad.head(5).astype(str).to_dict("records")
        self.issues.append(Issue(code, severity, message, n_, sample))

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error" and i.n > 0]

    def raise_if_errors(self) -> None:
        if self.errors:
            lines = [f"[{i.code}] {i.message} (n={i.n}) e.g. {i.sample[:2]}" for i in self.errors]
            raise DataReadinessError("Data readiness failed:\n" + "\n".join(lines))

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{k: v for k, v in i.__dict__.items() if k != "sample"}
                             for i in self.issues])


class DataReadinessError(RuntimeError):
    pass


def _expand_planogram(pog: pd.DataFrame) -> pd.DataFrame:
    """Planogram periods -> one row per store x SKU x week in force."""
    weeks = pog.week_to - pog.week_from + 1
    out = pog.loc[pog.index.repeat(weeks)].copy()
    out["week"] = out.week_from + out.groupby(level=0).cumcount()
    return out.reset_index(drop=True)


def validate(t: RawTables, cfg: Config) -> ValidationReport:
    r = ValidationReport()
    prod_ids, store_ids = set(t.product.sku_id), set(t.store.store_id)

    # --- Referential integrity -------------------------------------------
    for name, df in [("sales", t.sales), ("planogram", t.planogram)]:
        bad = df[~df.sku_id.isin(prod_ids) | ~df.store_id.isin(store_ids)]
        r.add(f"E01_{name}_fk", "error", f"{name} rows with unknown SKU or store", bad)
    bad = t.store_week[~t.store_week.store_id.isin(store_ids)]
    r.add("E01_store_week_fk", "error", "store_week rows with unknown store", bad)

    # --- Value domains -----------------------------------------------------
    s = t.sales
    r.add("E02_domain", "error", "negative units/price or facings < 1",
          s[(s.units < 0) | (s.price <= 0) | (s.facings < 1)])
    r.add("E03_revenue", "error", "revenue != units x price",
          s[(s.revenue - s.units * s.price).abs() > cfg.revenue_tolerance + 1e-9])

    # --- Planogram integrity ----------------------------------------------
    p = t.planogram.sort_values(["store_id", "sku_id", "week_from"])
    r.add("E04_period_order", "error", "planogram week_from > week_to",
          p[p.week_from > p.week_to])
    prev_to = p.groupby(["store_id", "sku_id"]).week_to.shift()
    r.add("E04_period_overlap", "error", "overlapping planogram periods for a store-SKU",
          p[prev_to >= p.week_from])

    pw = p.merge(t.product[["sku_id", "facing_width_in"]], on="sku_id")
    used = (pw.assign(inches=pw.facings * pw.facing_width_in)
              .groupby(["store_id", "week_from"], as_index=False).inches.sum()
              .merge(t.store[["store_id", "capacity_in", "format"]], on="store_id"))
    r.add("E05_over_capacity", "error", "planogram wider than the shelf",
          used[used.inches > used.capacity_in + 1e-9])

    # --- Sales vs planogram (the join everything depends on) ---------------
    pe = _expand_planogram(t.planogram)[["store_id", "sku_id", "week", "facings"]]
    j = s.merge(pe, on=["store_id", "sku_id", "week"], how="outer",
                suffixes=("", "_pog"), indicator=True)
    r.add("E06_sales_not_on_pog", "error", "sales row for a SKU not on the planogram that week",
          j[j._merge == "left_only"])
    r.add("E07_pog_without_sales", "error",
          "listed store-SKU-week with no sales row (missing data vs zero sales is ambiguous)",
          j[j._merge == "right_only"])
    both = j[j._merge == "both"]
    r.add("E06_facings_mismatch", "error", "sales facings differ from planogram in force",
          both[both.facings != both.facings_pog])

    launch = s.merge(t.product[["sku_id", "launch_week"]], on="sku_id")
    r.add("E08_pre_launch", "error", "sales before launch week",
          launch[launch.week < launch.launch_week])

    expected = len(store_ids) * cfg.n_weeks
    r.add("E09_store_week_coverage", "error", "store_week not complete for all stores x weeks",
          n=expected - len(t.store_week.drop_duplicates(["store_id", "week"])))

    # --- Warnings: things models must handle, not reject -------------------
    zero = s[s.units == 0]
    r.add("W01_zero_units", "warning",
          f"zero-unit weeks ({len(zero) / len(s):.2%}); log-linear models drop these, PPML keeps them",
          zero)
    ref = s.merge(t.product[["sku_id", "base_price"]], on="sku_id") \
           .merge(t.store[["store_id", "price_index"]], on="store_id")
    ratio = ref.price / (ref.base_price * ref.price_index)
    lo, hi = cfg.price_outlier_ratio
    r.add("W02_price_outlier", "warning", f"price outside [{lo}, {hi}] x reference price",
          ref[(ratio < lo) | (ratio > hi)])
    ps = s.groupby(["store_id", "sku_id"], as_index=False).promo_flag.mean()
    r.add("W03_promo_heavy", "warning",
          f"store-SKUs on promo > {cfg.max_promo_share:.0%} of weeks; base price poorly observed",
          ps[ps.promo_flag > cfg.max_promo_share])
    r.add("W04_no_availability_feed", "warning",
          "no stockout / availability field; OOS inferred by rule (biases elasticities toward 0 if missed)",
          n=1)
    fill = used.inches.sum() / used.capacity_in.sum()
    r.add("I01_shelf_fill", "info", f"shelf fill {fill:.1%}: space is a binding constraint", n=0)
    return r


# --------------------------------------------------------------------------
# Panel
# --------------------------------------------------------------------------
def as_of(df: pd.DataFrame, fit_until_week: int | None, week_col: str = "week") -> pd.DataFrame:
    """Truncate to the information set available at `fit_until_week`."""
    return df if fit_until_week is None else df[df[week_col] <= fit_until_week].copy()


def assert_no_leakage(df: pd.DataFrame, fit_until_week: int | None,
                      week_col: str = "week") -> None:
    if fit_until_week is not None and len(df) and df[week_col].max() > fit_until_week:
        raise AssertionError(f"leakage: data to week {df[week_col].max()} "
                             f"with fit_until_week={fit_until_week}")


def build_panel(t: RawTables, cfg: Config, fit_until_week: int | None = None) -> pd.DataFrame:
    s = as_of(t.sales, fit_until_week)
    pog = as_of(t.planogram, fit_until_week, week_col="week_from")

    # reset period each row belongs to (planogram period start)
    pe = _expand_planogram(pog)[["store_id", "sku_id", "week", "week_from"]] \
        .rename(columns={"week_from": "period_start"})
    df = (s.merge(pe, on=["store_id", "sku_id", "week"], how="left")
           .merge(t.product, on="sku_id", how="left")
           .merge(t.store, on="store_id", how="left")
           .merge(t.store_week, on=["store_id", "week"], how="left"))

    df["nest"] = df.category.astype(str) + "|" + df.segment.astype(str)
    df["market_size"] = df.footfall * cfg.category_penetration
    df["share"] = df.units / df.market_size
    df["unit_margin"] = df.price - df.unit_cost
    df["gross_margin"] = df.units * df.unit_margin
    df["inches"] = df.facings * df.facing_width_in
    df["ln_price"] = np.log(df.price)
    df["ln_facings"] = np.log(df.facings)
    df["weeks_since_reset"] = df.week - df.period_start

    # range structure in force that week (instrument candidates for module 05)
    g_sw = df.groupby(["store_id", "week"])
    df["n_listed"] = g_sw.sku_id.transform("size")
    df["n_in_nest"] = df.groupby(["store_id", "week", "nest"], observed=True).sku_id.transform("size")
    df["inside_share"] = g_sw.units.transform("sum") / df.market_size

    df = flag_stockouts(df, cfg)
    assert_no_leakage(df, fit_until_week)
    return df.sort_values(["store_id", "sku_id", "week"]).reset_index(drop=True)


def flag_stockouts(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Rule-based OOS suspicion.

    typical = median non-promo units for the store-SKU within the same reset
    period (facings are constant there, so a drop is not a space effect).
    Suspect if units < ratio x typical AND typical >= min_typical_units.
    The second condition matters: for a slow seller, a zero week is ordinary
    Poisson noise, and flagging it would delete real low-demand information.
    """
    key = ["store_id", "sku_id", "period_start"]
    typical = (df[df.promo_flag == 0].groupby(key).units.median()
               .rename("typical_units").reset_index())
    df = df.merge(typical, on=key, how="left")
    df["oos_suspect"] = ((df.typical_units >= cfg.oos_min_typical_units)
                         & (df.units < cfg.oos_ratio * df.typical_units)).astype("int8")
    return df


# --------------------------------------------------------------------------
# Range-change events (natural experiments)
# --------------------------------------------------------------------------
def build_range_events(t: RawTables, panel: pd.DataFrame,
                       fit_until_week: int | None = None) -> pd.DataFrame:
    """One row per store x SKU x reset (excluding the initial planogram).

    The planogram is a PLAN: the range for the period starting at
    fit_until_week + 1 is known before any of its sales are. So a fold with
    cut-off w includes the reset at w + 1 (that is the decision a back-test
    evaluates). Pre-period sales stats come from the truncated panel only.
    """
    horizon = None if fit_until_week is None else fit_until_week + 1
    pog = as_of(t.planogram, horizon, week_col="week_from")

    periods = (pog[["store_id", "week_from"]].drop_duplicates()
               .sort_values(["store_id", "week_from"]))
    periods["pre_period_start"] = periods.groupby("store_id").week_from.shift()
    periods = (periods.dropna(subset=["pre_period_start"])
               .astype({"pre_period_start": "int64"})
               .rename(columns={"week_from": "reset_week"}))

    pre = periods.merge(pog.rename(columns={"week_from": "pre_period_start", "facings": "facings_pre"})
                        [["store_id", "pre_period_start", "sku_id", "facings_pre"]],
                        on=["store_id", "pre_period_start"])
    post = periods.merge(pog.rename(columns={"week_from": "reset_week", "facings": "facings_post"})
                         [["store_id", "reset_week", "sku_id", "facings_post"]],
                         on=["store_id", "reset_week"])
    ev = pre.merge(post, on=["store_id", "reset_week", "pre_period_start", "sku_id"], how="outer")
    ev[["facings_pre", "facings_post"]] = ev[["facings_pre", "facings_post"]].fillna(0).astype(int)

    first_listed = pog.groupby(["store_id", "sku_id"], as_index=False).week_from.min() \
                      .rename(columns={"week_from": "first_listed_week"})
    ev = ev.merge(first_listed, on=["store_id", "sku_id"]) \
           .merge(t.product[["sku_id", "category", "segment", "brand", "pack_size", "facing_width_in",
                             "launch_week"]], on="sku_id")

    removed = (ev.facings_pre > 0) & (ev.facings_post == 0)
    added = (ev.facings_pre == 0) & (ev.facings_post > 0)
    changed = (ev.facings_pre > 0) & (ev.facings_post > 0) & (ev.facings_pre != ev.facings_post)
    ev["event_type"] = np.select(
        [removed, added & (ev.launch_week == ev.reset_week),
         added & (ev.first_listed_week < ev.reset_week), added, changed],
        ["delist", "launch", "relist", "list", "facing_change"], default="unchanged")

    # nest sizes before / after: the within-nest share instrument in module 05
    pog_nest = pog.merge(t.product[["sku_id", "category", "segment"]], on="sku_id")
    pog_nest["nest"] = pog_nest.category.astype(str) + "|" + pog_nest.segment.astype(str)
    nest_n = (pog_nest.groupby(["store_id", "week_from", "nest"], observed=True).size()
                      .rename("n").reset_index())
    ev["nest"] = ev.category.astype(str) + "|" + ev.segment.astype(str)
    for side, col in [("pre_period_start", "n_in_nest_pre"), ("reset_week", "n_in_nest_post")]:
        ev = ev.merge(nest_n.rename(columns={"week_from": side, "n": col}),
                      on=["store_id", side, "nest"], how="left")
    ev[["n_in_nest_pre", "n_in_nest_post"]] = ev[["n_in_nest_pre", "n_in_nest_post"]] \
        .fillna(0).astype(int)

    # pre-period performance (the variable the planner selected delists on)
    pre_stats = (panel.groupby(["store_id", "sku_id", "period_start"], as_index=False)
                 .agg(pre_units_wk=("units", "mean"), pre_gm_wk=("gross_margin", "mean"),
                      pre_weeks_observed=("week", "size"))
                 .rename(columns={"period_start": "pre_period_start"}))
    ev = ev.merge(pre_stats, on=["store_id", "sku_id", "pre_period_start"], how="left")
    ev["pre_units_per_inch_wk"] = ev.pre_units_wk / ev.facing_width_in
    ev = ev.drop(columns=["first_listed_week", "facing_width_in"])
    return ev.sort_values(["reset_week", "store_id", "event_type", "sku_id"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# Readiness summary
# --------------------------------------------------------------------------
def summarise(panel: pd.DataFrame, events: pd.DataFrame, t: RawTables) -> dict:
    by_fmt = panel.groupby(["format", "store_id", "week"], observed=True).agg(
        n_listed=("sku_id", "size"), inches=("inches", "sum"), cap=("capacity_in", "first"))
    fmt = by_fmt.groupby("format", observed=True).agg(
        avg_range=("n_listed", "mean"), shelf_fill=("inches", "sum"))
    fmt["shelf_fill"] = fmt.shelf_fill / by_fmt.groupby("format", observed=True).cap.sum()
    ev_counts = events.groupby(["reset_week", "event_type"]).size().unstack(fill_value=0)

    delists = events[events.event_type == "delist"]
    kept = events[events.event_type.isin(["unchanged", "facing_change"])]
    return {
        "n_rows": int(len(panel)),
        "n_stores": int(panel.store_id.nunique()),
        "n_skus": int(panel.sku_id.nunique()),
        "weeks": [int(panel.week.min()), int(panel.week.max())],
        "reset_weeks": sorted(int(w) for w in t.planogram.week_from.unique()
                              if w <= panel.week.max()),
        "zero_unit_share": float((panel.units == 0).mean()),
        "oos_suspect_share": float(panel.oos_suspect.mean()),
        "promo_week_share": float(panel.promo_flag.mean()),
        "by_format": fmt.round(3).to_dict("index"),
        "events": {str(k): v for k, v in ev_counts.to_dict("index").items()},
        # selection check: delisted SKUs sold far less per inch than SKUs kept
        "delist_selection": {
            "delisted_units_per_inch_wk": float(delists.pre_units_per_inch_wk.median()),
            "kept_units_per_inch_wk": float(kept.pre_units_per_inch_wk.median()),
        },
    }
