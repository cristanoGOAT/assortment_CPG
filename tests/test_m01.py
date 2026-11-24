"""Contract tests for module 01. These guard the assumptions later modules rely on."""
import shutil

import pandas as pd
import pytest

from assortment import m01_readiness as m01
from assortment.config import load_config
from assortment.io import ContractError, load_raw


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def raw(cfg):
    return load_raw(cfg.paths.raw)


@pytest.fixture
def raw_copy(cfg, tmp_path):
    shutil.copytree(cfg.paths.raw, tmp_path / "raw")
    return tmp_path / "raw"


# --- contracts -------------------------------------------------------------
def test_clean_data_has_no_errors(raw, cfg):
    assert m01.validate(raw, cfg).errors == []


def test_renamed_column_fails_fast(raw_copy):
    f = raw_copy / "fact_sales_store_sku_week.csv"
    df = pd.read_csv(f).rename(columns={"units": "qty"})
    df.to_csv(f, index=False)
    with pytest.raises(ContractError, match="missing columns"):
        load_raw(raw_copy)


def test_duplicate_key_fails_fast(raw_copy):
    f = raw_copy / "fact_store_week.csv"
    df = pd.read_csv(f)
    pd.concat([df, df.head(1)]).to_csv(f, index=False)
    with pytest.raises(ContractError, match="duplicate keys"):
        load_raw(raw_copy)


def test_facings_mismatch_is_an_error(raw_copy, cfg):
    f = raw_copy / "fact_sales_store_sku_week.csv"
    df = pd.read_csv(f)
    df.loc[0, "facings"] += 1
    df.to_csv(f, index=False)
    r = m01.validate(load_raw(raw_copy), cfg)
    assert any(i.code == "E06_facings_mismatch" for i in r.errors)
    with pytest.raises(m01.DataReadinessError):
        r.raise_if_errors()


def test_missing_sales_row_is_an_error(raw_copy, cfg):
    """A listed week with no row is ambiguous: zero demand or missing feed?"""
    f = raw_copy / "fact_sales_store_sku_week.csv"
    pd.read_csv(f).iloc[1:].to_csv(f, index=False)
    r = m01.validate(load_raw(raw_copy), cfg)
    assert any(i.code == "E07_pog_without_sales" for i in r.errors)


# --- information discipline -------------------------------------------------
@pytest.mark.parametrize("w", [17, 25, 35])
def test_panel_respects_cutoff(raw, cfg, w):
    panel = m01.build_panel(raw, cfg, fit_until_week=w)
    assert panel.week.max() == w
    # OOS "typical" levels must come from the fit window only
    full = m01.build_panel(raw, cfg)
    last = full[full.period_start <= w].period_start.max()
    a = panel[panel.period_start == last].groupby(["store_id", "sku_id"]).typical_units.first()
    b = full[full.period_start == last].groupby(["store_id", "sku_id"]).typical_units.first()
    if w < full[full.period_start == last].week.max():
        assert not a.equals(b.loc[a.index])  # truncated period => different medians


def test_assert_no_leakage_trips(raw, cfg):
    full = m01.build_panel(raw, cfg)
    with pytest.raises(AssertionError, match="leakage"):
        m01.assert_no_leakage(full, 17)


def test_fold_includes_next_reset_as_known_plan(raw, cfg):
    panel = m01.build_panel(raw, cfg, fit_until_week=17)
    ev = m01.build_range_events(raw, panel, fit_until_week=17)
    assert set(ev.reset_week) == {18}          # decision being evaluated is present
    assert ev.pre_period_start.max() <= 17      # stats only from the fit window
    assert (ev.pre_weeks_observed.dropna() <= 17).all()


# --- semantics --------------------------------------------------------------
def test_event_types_match_facings(raw, cfg):
    panel = m01.build_panel(raw, cfg)
    ev = m01.build_range_events(raw, panel)
    d = ev[ev.event_type == "delist"]
    assert (d.facings_pre > 0).all() and (d.facings_post == 0).all()
    launches = ev[ev.event_type == "launch"]
    assert (launches.launch_week == launches.reset_week).all()


def test_nest_counts_agree_with_panel(raw, cfg):
    panel = m01.build_panel(raw, cfg)
    ev = m01.build_range_events(raw, panel)
    at_reset = (panel[panel.week == panel.period_start]
                .groupby(["store_id", "week", "nest"], observed=True).sku_id.size())
    sample = ev[ev.facings_post > 0].head(200)
    for r in sample.itertuples():
        assert at_reset.loc[(r.store_id, r.reset_week, r.segment)] == r.n_in_nest_post


def test_delists_are_selected_on_weak_sales(raw, cfg):
    """Documents the selection trap that modules 05 and 08 must handle."""
    panel = m01.build_panel(raw, cfg)
    s = m01.summarise(panel, m01.build_range_events(raw, panel), raw)["delist_selection"]
    assert s["delisted_units_per_inch_wk"] < 0.5 * s["kept_units_per_inch_wk"]
