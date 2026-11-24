"""Tests for the demand engine, estimation, optimiser and back-test guards."""
import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

from assortment import m01_readiness as m01
from assortment import m05_demand as m05
from assortment import m07_optimise as m07
from assortment import nested_logit as nl
from assortment.config import load_config
from assortment.io import load_raw
from assortment.validation import true_model

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def raw(cfg):
    return load_raw(cfg.paths.raw)


@pytest.fixture(scope="module")
def panel(raw, cfg):
    return m01.build_panel(raw, cfg)


@pytest.fixture(scope="module")
def tm(cfg, raw):
    return true_model(cfg, raw.product, raw.store)


# --- nested logit core ------------------------------------------------------
def test_probs_valid_and_iia_within_nest_only(tm):
    rng = np.random.default_rng(0)
    V = rng.normal(-3, 1, (1, len(tm.skus)))
    mask = np.ones_like(V, bool)
    P, Pc, _ = nl.nl_probs(V, mask, tm.onehot, tm.lam)
    assert 0 < P.sum() < 1 and np.allclose((Pc @ tm.onehot)[0][(tm.onehot.sum(0) > 0)], 1)
    nests = np.array(tm.nests)
    a, b = np.flatnonzero(nests == nests[0])[:2]          # same nest
    c = np.flatnonzero(nests != nests[0])[0]               # other nest
    m2 = mask.copy(); m2[0, np.flatnonzero(nests == nests[c])[1]] = False   # drop a SKU in c's nest
    P2, *_ = nl.nl_probs(V, m2, tm.onehot, tm.lam)
    assert np.isclose(P[0, a] / P[0, b], P2[0, a] / P2[0, b])          # IIA holds within a nest
    m3 = mask.copy(); m3[0, np.flatnonzero(nests == nests[0])[2]] = False  # drop a SKU in a's nest
    P3, *_ = nl.nl_probs(V, m3, tm.onehot, tm.lam)
    assert not np.isclose(P[0, a] / P[0, c], P3[0, a] / P3[0, c])      # but not across nests


def test_profit_gradient_matches_finite_difference(tm, raw, panel):
    ctx = nl.build_context(tm, raw.product, raw.store, panel).subset(["ST01", "ST02"])
    V = tm.utility(ctx.store_ids, ctx.price, np.full(ctx.price.shape, 3.0), np.zeros_like(ctx.price))
    mask = np.ones_like(V, bool)

    def profit(V_):
        P, *_ = nl.nl_probs(V_, mask, tm.onehot, tm.lam)
        return (ctx.M[:, None] * P * ctx.margin).sum()

    P, Pc, _ = nl.nl_probs(V, mask, tm.onehot, tm.lam)
    g = nl.profit_gradient(P, Pc, ctx.margin, ctx.M, tm.onehot, tm.lam)
    for s, j in [(0, 3), (1, 20)]:
        e = np.zeros_like(V); e[s, j] = 1e-6
        assert np.isclose(g[s, j], (profit(V + e) - profit(V - e)) / 2e-6, rtol=1e-4)


def test_greedy_respects_shelf_and_bounds(tm, raw, panel):
    ctx = nl.build_context(tm, raw.product, raw.store, panel).subset(["ST02"])
    listed = np.ones(len(tm.skus), bool)
    listed[::2] = False
    f = nl.greedy_facings(tm, ctx, listed, f_min=1, f_max=12)
    assert (f[~listed] == 0).all() and (f[listed] >= 1).all() and f.max() <= 12
    assert (f * ctx.width).sum() <= ctx.capacity[0] + 1e-9


# --- estimation ---------------------------------------------------------------
def test_m05_recovers_true_parameters(panel, raw, cfg):
    r = m05.run(panel, raw.product, raw.store, cfg, n_bootstrap=0)
    th = r["theta"]
    assert abs(th["beta_price"] + 1.3) < 0.15
    assert abs(th["gamma_space"] - 0.15) < 0.02
    assert abs(th["sigma"] - 0.4) < 0.05
    assert r["first_stage"]["first_stage_F"] > 10


def test_m05_flags_unidentified_space_effect(raw, cfg):
    """Weeks 1-17 sit in one planogram period: gamma must come from the prior, flagged."""
    p17 = m01.build_panel(raw, cfg, 17)
    r = m05.run(p17, raw.product, raw.store, cfg, n_bootstrap=0)
    assert r["identification"]["gamma_space"] is False
    assert r["theta"]["gamma_space"] == cfg.section("demand")["gamma_space_prior"]
    assert "ln_n_in_nest" not in r["identification"]["instruments"]


# --- optimiser ----------------------------------------------------------------
def _sub_model(tm, skus):
    idx = [tm.sku_idx[s] for s in skus]
    return nl.NestedLogitModel(tm.beta_price, tm.gamma_space, tm.beta_promo, tm.lam, list(skus),
                               [tm.nests[i] for i in idx], tm.delta[tm.delta.sku_id.isin(skus)])


def test_ils_matches_brute_force_on_small_instance(tm, raw, panel, cfg):
    skus = tm.skus[:10]
    sm = _sub_model(tm, skus)
    ctx = nl.build_context(sm, raw.product, raw.store, panel).subset(["ST02"])
    base = np.ones(len(skus), bool)
    opt = m07.RangeOptimiser(sm, ctx, base, baseline_units=0.0, cfg=cfg, enforce_trust_region=False)
    best_bf = max((s for L in itertools.product([0, 1], repeat=len(skus))
                   if (s := opt.score(np.array(L, bool))) is not None), key=lambda s: s.profit)
    best_ils = opt.solve(base, restarts=3, seed=0)
    assert best_ils.profit >= best_bf.profit * 0.999


def test_trust_region_and_nest_coverage(tm, raw, panel, cfg):
    ctx = nl.build_context(tm, raw.product, raw.store, panel).subset(["ST05"])
    base = np.ones(len(tm.skus), bool)
    opt = m07.RangeOptimiser(tm, ctx, base, baseline_units=0.0, cfg=cfg)
    sol = opt.solve(base, restarts=1, seed=0)
    assert (sol.listed != base).sum() <= cfg.section("optimise")["max_changes"]
    nest_ids = tm.onehot.argmax(1)
    assert (np.bincount(nest_ids[sol.listed], minlength=tm.onehot.shape[1]) >= 1).all()
