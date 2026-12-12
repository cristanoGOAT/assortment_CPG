"""Module 07: store clustering and range optimisation.

Decision per cluster c: listing L (which SKUs) and common integer facings f.
Objective: weekly category gross margin summed over member stores, each
store scored with ITS OWN demand (delta, market size, price index).
Hard constraints: shelf capacity (smallest store in cluster), facing bounds,
>= min_per_nest SKUs per need state, must-carry list, at most max_changes
listing changes vs the cluster's current range (trust region), and category
units >= sales_floor x current units.

Search: MIQP (Mixed-Integer Quadratic Programming) solved by SCIP.
  - Quadratic approximation of nested logit profit around reference point
  - Binary listing variables z_j, integer facing variables f_j
  - Linked: f_min * z_j <= f_j <= f_max * z_j
  - Sequential refinement: re-linearise and re-solve until convergence

Fallback: iterated local search (ILS) if SCIP is unavailable or infeasible.

Clustering: k-means on store taste profiles (delta deviations) + capacity.
k is chosen by the COST OF CLUSTERING: margin lost vs store-level optima.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config
from .nested_logit import NestedLogitModel, StoreContext, evaluate, greedy_facings


# --------------------------------------------------------------------------
# Clustering
# --------------------------------------------------------------------------
def store_features(model: NestedLogitModel, ctx: StoreContext) -> np.ndarray:
    D = model.delta_mat - model.delta_mat.mean(axis=0, keepdims=True)   # taste deviations
    cap = np.log(ctx.capacity)[:, None]
    X = np.hstack([D, 3 * (cap - cap.mean()) / cap.std()])               # capacity weighted up
    return (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)


def kmeans(X: np.ndarray, k: int, seed: int, n_init: int = 20, iters: int = 100) -> np.ndarray:
    rng = np.random.default_rng(seed)
    best, best_inertia = None, np.inf
    for _ in range(n_init):
        c = [X[rng.integers(len(X))]]
        for _ in range(1, k):  # k-means++
            d2 = np.min(((X[:, None, :] - np.array(c)[None]) ** 2).sum(-1), axis=1)
            c.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        C = np.array(c)
        for _ in range(iters):
            lab = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
            newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
            if np.allclose(newC, C):
                break
            C = newC
        inertia = ((X - C[lab]) ** 2).sum()
        if inertia < best_inertia:
            best, best_inertia = lab, inertia
    return best


# --------------------------------------------------------------------------
# Optimiser
# --------------------------------------------------------------------------
@dataclass
class Solution:
    listed: np.ndarray
    facings: np.ndarray
    profit: float
    units: float
    profit_by_store: np.ndarray


class RangeOptimiser:
    def __init__(self, model: NestedLogitModel, ctx: StoreContext, baseline_listed: np.ndarray,
                 baseline_units: float, cfg: Config, max_size: int | None = None,
                 enforce_trust_region: bool = True):
        o = cfg.section("optimise")
        self.m, self.ctx, self.base = model, ctx, baseline_listed.astype(bool)
        self.f_min, self.f_max = o["f_min"], o["f_max"]
        self.min_per_nest = o["min_per_nest"]
        self.must = np.isin(model.skus, o.get("must_carry", []))
        self.max_changes = o["max_changes"] if enforce_trust_region else 10 ** 6
        self.floor_units = o["sales_floor"] * baseline_units
        self.max_size = max_size
        self.nest_ids = model.onehot.argmax(1)
        self.active_nests = np.unique(self.nest_ids[baseline_listed.astype(bool)])
        self.cache: dict[bytes, Solution | None] = {}
        self.n_evals = 0

    def feasible(self, L: np.ndarray) -> bool:
        if (self.must & ~L).any():
            return False
        counts = np.bincount(self.nest_ids[L], minlength=self.m.onehot.shape[1])
        if (counts[self.active_nests] < self.min_per_nest).any():
            return False
        if (L != self.base).sum() > self.max_changes:
            return False
        if self.max_size is not None and L.sum() > self.max_size:
            return False
        return True

    def score(self, L: np.ndarray) -> Solution | None:
        key = np.packbits(L).tobytes()
        if key in self.cache:
            return self.cache[key]
        sol = None
        if self.feasible(L):
            f = greedy_facings(self.m, self.ctx, L, self.f_min, self.f_max)
            if f is not None:
                r = evaluate(self.m, self.ctx, L, f)
                self.n_evals += 1
                if r["cat_units"] >= self.floor_units:
                    sol = Solution(L.copy(), f, r["profit"], r["cat_units"], r["profit_by_store"])
        self.cache[key] = sol
        return sol

    def neighbours(self, L: np.ndarray, rng) -> list[np.ndarray]:
        out = []
        on, off = np.flatnonzero(L), np.flatnonzero(~L)
        for i in on:
            x = L.copy(); x[i] = False; out.append(x)
        for j in off:
            x = L.copy(); x[j] = True; out.append(x)
        for i in on:
            for j in off[self.nest_ids[off] == self.nest_ids[i]]:
                x = L.copy(); x[i] = False; x[j] = True; out.append(x)
        rng.shuffle(out)
        return out

    def local_search(self, sol: Solution, rng) -> Solution:
        improved = True
        while improved:
            improved = False
            for x in self.neighbours(sol.listed, rng):
                s = self.score(x)
                if s is not None and s.profit > sol.profit + 1e-9:
                    sol, improved = s, True
                    break
        return sol

    def solve(self, start: np.ndarray, restarts: int, seed: int) -> Solution:
        rng = np.random.default_rng(seed)
        cur = self.score(start)
        if cur is None:
            raise ValueError("start listing infeasible")
        best = cur = self.local_search(cur, rng)
        for _ in range(restarts):
            x = cur.listed.copy()
            for _ in range(2):  # perturbation: two random feasible moves
                cands = [n for n in self.neighbours(x, rng)[:30] if self.score(n) is not None]
                if cands:
                    x = cands[0]
            s = self.score(x)
            if s is None:
                continue
            s = self.local_search(s, rng)
            if s.profit > best.profit:
                best = s
            cur = s if s.profit >= cur.profit else cur
        return best


# --------------------------------------------------------------------------
# MIQP optimiser (SCIP via pyscipopt)
# --------------------------------------------------------------------------
def _profit_and_grad(model, ctx, listed, facings):
    """Evaluate profit and its gradient w.r.t. log-facings at the current point."""
    from .nested_logit import evaluate, profit_gradient
    S, J = len(ctx.store_ids), len(model.skus)
    L = np.broadcast_to(listed, (S, J))
    f = np.broadcast_to(facings, (S, J)).astype(float)
    promo = np.zeros((S, J))
    P, Pc, Pn = model.probs(ctx.store_ids, ctx.price, np.where(L, f, 1.0), promo, L)
    units = ctx.M[:, None] * P
    gm = units * ctx.margin
    profit = gm.sum()
    cat_units = units.sum()
    g = profit_gradient(P, Pc, ctx.margin, ctx.M, model.onehot, model.lam)
    dpi_dlnf = g * model.gamma_space
    grad_f = dpi_dlnf.sum(axis=0)
    return profit, cat_units, grad_f, gm.sum(axis=1)


def _hessian_fd(model, ctx, listed, facings, grad0, eps=0.05):
    """Diagonal Hessian of profit w.r.t. log-facings by finite differences."""
    J = len(model.skus)
    H_diag = np.zeros(J)
    for j in range(J):
        if not listed[j]:
            continue
        f_up = facings.copy()
        f_up[j] = facings[j] * np.exp(eps)
        _, _, g_up, _ = _profit_and_grad(model, ctx, listed, f_up)
        H_diag[j] = (g_up[j] - grad0[j]) / eps
    return H_diag


class MIQPOptimiser:
    """MIQP range optimiser using SCIP.

    Approximates nested logit profit with a quadratic in log-facings around a
    reference point, then solves a joint listing + facings MIQP. Iterates
    (re-linearise around the MIQP solution) until convergence.
    """

    def __init__(self, model: NestedLogitModel, ctx: StoreContext, baseline_listed: np.ndarray,
                 baseline_units: float, cfg: Config, max_size: int | None = None,
                 enforce_trust_region: bool = True):
        o = cfg.section("optimise")
        self.m, self.ctx = model, ctx
        self.base = baseline_listed.astype(bool)
        self.J = len(model.skus)
        self.f_min, self.f_max = o["f_min"], o["f_max"]
        self.min_per_nest = o["min_per_nest"]
        self.must = np.isin(model.skus, o.get("must_carry", []))
        self.max_changes = o["max_changes"] if enforce_trust_region else 10 ** 6
        self.floor_units = o["sales_floor"] * baseline_units
        self.max_size = max_size
        self.nest_ids = model.onehot.argmax(1)
        self.active_nests = np.unique(self.nest_ids[baseline_listed.astype(bool)])
        self.cap = ctx.capacity.min()
        self.width = ctx.width
        self.n_evals = 0
        self.cache: dict[bytes, Solution | None] = {}

    def score(self, L: np.ndarray) -> Solution | None:
        """Evaluate a listing (greedy facings) — compatible with drop_path_frontier."""
        key = np.packbits(L).tobytes()
        if key in self.cache:
            return self.cache[key]
        f = greedy_facings(self.m, self.ctx, L, self.f_min, self.f_max)
        if f is None:
            self.cache[key] = None
            return None
        r = evaluate(self.m, self.ctx, L, f)
        self.n_evals += 1
        if r["cat_units"] < self.floor_units:
            self.cache[key] = None
            return None
        sol = Solution(L.copy(), f, r["profit"], r["cat_units"], r["profit_by_store"])
        self.cache[key] = sol
        return sol

    def _build_qp(self, ref_listed, ref_facings):
        """Build quadratic approximation around reference point."""
        profit0, units0, grad, _ = _profit_and_grad(
            self.m, self.ctx, ref_listed, ref_facings)
        H_diag = _hessian_fd(self.m, self.ctx, ref_listed, ref_facings, grad)
        ln_f0 = np.log(np.maximum(ref_facings, 1.0))
        return profit0, units0, grad, H_diag, ln_f0

    def _units_grad(self, ref_listed, ref_facings):
        """Gradient of category units w.r.t. log-facings (for sales floor)."""
        from .nested_logit import profit_gradient
        S, J = len(self.ctx.store_ids), self.J
        L = np.broadcast_to(ref_listed, (S, J))
        f = np.broadcast_to(ref_facings, (S, J)).astype(float)
        promo = np.zeros((S, J))
        P, Pc, _ = self.m.probs(self.ctx.store_ids, self.ctx.price,
                                 np.where(L, f, 1.0), promo, L)
        ones_margin = np.ones_like(self.ctx.margin)
        g = profit_gradient(P, Pc, ones_margin, self.ctx.M, self.m.onehot, self.m.lam)
        return (g * self.m.gamma_space).sum(axis=0)

    def solve(self, start: np.ndarray, max_iter: int = 5, time_limit: float = 120.0) -> Solution:
        from pyscipopt import Model as SCIPModel

        ref_L = start.astype(bool).copy()
        ref_f = greedy_facings(self.m, self.ctx, ref_L, self.f_min, self.f_max)
        if ref_f is None:
            raise ValueError("start listing infeasible (does not fit shelf)")

        best_sol = None
        for iteration in range(max_iter):
            profit0, units0, grad, H_diag, ln_f0 = self._build_qp(ref_L, ref_f)
            u_grad = self._units_grad(ref_L, ref_f)
            self.n_evals += 2 + self.J

            scip = SCIPModel()
            scip.setParam("limits/time", time_limit)
            scip.setParam("display/verblevel", 0)

            z = {}  # binary listing
            f = {}  # integer facings
            lf = {}  # continuous log-facings
            for j in range(self.J):
                z[j] = scip.addVar(f"z_{j}", vtype="B")
                f[j] = scip.addVar(f"f_{j}", vtype="I", lb=0, ub=self.f_max)
                lf[j] = scip.addVar(f"lf_{j}", vtype="C",
                                     lb=0.0, ub=np.log(self.f_max + 1))

            # linking: f_min * z <= f <= f_max * z
            for j in range(self.J):
                scip.addCons(f[j] >= self.f_min * z[j])
                scip.addCons(f[j] <= self.f_max * z[j])

            # log-facing approximation: lf_j ~ ln(f_j)
            # piecewise linear: for each integer k in [f_min..f_max], ln(k)
            # We approximate with: lf_j <= ln(f_max) * z_j, lf_j >= 0
            # and a secant linking lf to f over [f_min, f_max]
            for j in range(self.J):
                scip.addCons(lf[j] <= np.log(self.f_max) * z[j])
                # secant: lf >= ln(f_min) + (ln(f_max)-ln(f_min))/(f_max-f_min) * (f-f_min)
                if self.f_max > self.f_min:
                    slope = (np.log(self.f_max) - np.log(self.f_min)) / (self.f_max - self.f_min)
                    scip.addCons(lf[j] >= np.log(self.f_min) * z[j]
                                 + slope * (f[j] - self.f_min * z[j]))
                    # tangent at midpoint for tighter bound
                    f_mid = (self.f_min + self.f_max) / 2
                    scip.addCons(lf[j] <= np.log(f_mid) * z[j] + (1.0 / f_mid) * (f[j] - f_mid * z[j]))

            # shelf capacity
            scip.addCons(sum(self.width[j] * f[j] for j in range(self.J)) <= self.cap)

            # must-carry
            for j in range(self.J):
                if self.must[j]:
                    scip.addCons(z[j] >= 1)

            # min per nest
            for n in self.active_nests:
                members = [j for j in range(self.J) if self.nest_ids[j] == n]
                scip.addCons(sum(z[j] for j in members) >= self.min_per_nest)

            # trust region
            adds = [z[j] for j in range(self.J) if not self.base[j]]
            drops = [1 - z[j] for j in range(self.J) if self.base[j]]
            if adds or drops:
                scip.addCons(sum(adds) + sum(drops) <= self.max_changes)

            # max range size
            if self.max_size is not None:
                scip.addCons(sum(z[j] for j in range(self.J)) <= self.max_size)

            # sales floor (linearised around reference)
            scip.addCons(
                units0 + sum(u_grad[j] * (lf[j] - ln_f0[j] * z[j]) for j in range(self.J)
                             if ref_L[j])
                >= self.floor_units)

            # objective: maximise quadratic approximation of profit
            # pi ~ pi0 + g'(lf - lf0) + 0.5*(lf-lf0)' diag(H) (lf-lf0)
            # SCIP minimises, so negate
            obj = scip.addVar("obj", vtype="C", lb=-1e15, ub=1e15)
            linear_terms = []
            quad_terms = []
            for j in range(self.J):
                if not ref_L[j] and abs(grad[j]) < 1e-12:
                    continue
                dlf = lf[j] - ln_f0[j] * z[j]
                linear_terms.append(-grad[j] * dlf)
                if H_diag[j] < -1e-12:
                    # concave direction: 0.5 * H * dlf^2, H<0 so -0.5*|H|*dlf^2
                    # approximate with auxiliary variable for SCIP
                    aux = scip.addVar(f"sq_{j}", vtype="C", lb=0, ub=np.log(self.f_max)**2)
                    scip.addCons(aux >= dlf * dlf)
                    quad_terms.append(0.5 * abs(H_diag[j]) * aux)

            scip.addCons(obj == sum(linear_terms) + sum(quad_terms))
            scip.setObjective(obj, "minimize")

            scip.optimize()

            if scip.getStatus() not in ("optimal", "bestsollimit", "timelimit"):
                break

            sol = scip.getBestSol()
            if sol is None:
                break

            new_L = np.array([scip.getVal(z[j]) > 0.5 for j in range(self.J)])
            new_f_raw = np.array([max(0, round(scip.getVal(f[j]))) for j in range(self.J)])
            new_f = np.where(new_L, np.clip(new_f_raw, self.f_min, self.f_max), 0).astype(float)

            # polish facings with greedy fill (the QP log-facing approx is loose)
            polished_f = greedy_facings(self.m, self.ctx, new_L, self.f_min, self.f_max)
            if polished_f is None:
                new_f_use = new_f
            else:
                new_f_use = polished_f

            r = evaluate(self.m, self.ctx, new_L, new_f_use)
            self.n_evals += 1
            candidate = Solution(new_L.copy(), new_f_use, r["profit"], r["cat_units"],
                                 r["profit_by_store"])

            if r["cat_units"] >= self.floor_units:
                if best_sol is None or candidate.profit > best_sol.profit:
                    best_sol = candidate

            # convergence check: listing didn't change
            if np.array_equal(new_L, ref_L):
                break

            ref_L, ref_f = new_L, new_f_use
            scip.freeProb()

        if best_sol is None:
            raise ValueError("MIQP did not find a feasible solution")
        return best_sol


# --------------------------------------------------------------------------
# Orchestration helpers
# --------------------------------------------------------------------------
def cluster_baseline(listed_cur: np.ndarray, members: np.ndarray) -> np.ndarray:
    """Cluster's current range = SKUs listed in at least half its stores."""
    return listed_cur[members].mean(axis=0) >= 0.5


def optimise_cluster(model, ctx, members, listed_cur, fac_cur, cfg, restarts, seed,
                     enforce_trust_region=True, max_size=None):
    stores = [ctx.store_ids[i] for i in members]
    c = ctx.subset(stores)
    cur = evaluate(model, c, listed_cur[members], fac_cur[members])
    base_L = cluster_baseline(listed_cur, members)

    # check baseline feasibility for floor relaxation
    base_f = greedy_facings(model, c, base_L, cfg.section("optimise")["f_min"],
                            cfg.section("optimise")["f_max"])
    if base_f is None:
        raise ValueError(f"baseline range does not fit the smallest shelf in {stores}")
    base_eval = evaluate(model, c, base_L, base_f)
    base_common_profit = base_eval["profit"]
    effective_floor = min(cfg.section("optimise")["sales_floor"] * cur["cat_units"],
                          base_eval["cat_units"])

    # primary: MIQP via SCIP
    import logging
    log = logging.getLogger("assortment")
    try:
        miqp = MIQPOptimiser(model, c, base_L, cur["cat_units"], cfg,
                              max_size=max_size, enforce_trust_region=enforce_trust_region)
        miqp.floor_units = effective_floor
        best = miqp.solve(base_L)
        log.debug("MIQP solved cluster %s: profit=%.1f, evals=%d", stores[0], best.profit, miqp.n_evals)
        opt = miqp
    except Exception as e:
        log.warning("MIQP failed for cluster %s, falling back to ILS: %s", stores[0], e)
        opt = RangeOptimiser(model, c, base_L, cur["cat_units"], cfg,
                              max_size=max_size, enforce_trust_region=enforce_trust_region)
        opt.floor_units = effective_floor
        opt.cache.clear()
        best = opt.solve(base_L, restarts, seed)

    return {"stores": stores, "solution": best, "current_profit": cur["profit"],
            "current_units": cur["cat_units"], "current_by_store": cur["profit_by_store"],
            "baseline_listed": base_L, "baseline_common_profit": base_common_profit,
            "optimiser": opt}


def drop_path_frontier(opt: RangeOptimiser, sol: Solution, min_size: int) -> pd.DataFrame:
    """Margin vs range size: from the optimum, repeatedly drop the SKU whose
    removal costs least (trust region and floor relaxed for the frontier)."""
    opt.max_changes, opt.floor_units = 10 ** 6, 0.0
    opt.cache.clear()
    rows, L = [], sol.listed.copy()
    s = opt.score(L)
    rows.append((int(L.sum()), s.profit, s.units))
    while L.sum() > min_size:
        best = None
        for i in np.flatnonzero(L):
            x = L.copy(); x[i] = False
            r = opt.score(x)
            if r is not None and (best is None or r.profit > best.profit):
                best = r
        if best is None:
            break
        L = best.listed
        rows.append((int(L.sum()), best.profit, best.units))
    return pd.DataFrame(rows, columns=["range_size", "gm_wk", "units_wk"])


def stability_labels(model, model_draws, ctx, members, listed_cur, fac_cur, cfg, base_L, skus,
                     seed) -> pd.DataFrame:
    """Selection frequency across parameter draws, separated from search noise.

    param_freq  share of re-optimisations under bootstrap draws that list the SKU
    search_freq share of re-runs on the BASE model with different seeds
    A SKU that flips across seeds is a near-tie: the objective barely cares,
    which is a different message from "the parameters are uncertain".
    """
    def _freq(models, seeds):
        return np.mean([optimise_cluster(m, ctx, members, listed_cur, fac_cur, cfg, restarts=1,
                                         seed=sd)["solution"].listed for m, sd in zip(models, seeds)], axis=0)
    n = len(model_draws)
    pf_ = _freq(model_draws, [seed + k for k in range(n)])
    sf_ = _freq([model] * n, [seed + 100 + k for k in range(n)])
    firm = lambda f: np.select([f >= 0.9, f <= 0.1], [1, 0], -1)  # noqa: E731
    p_state, s_state = firm(pf_), firm(sf_)
    lab = np.where(base_L, np.select([p_state == 1, p_state == 0], ["retain", "delist"], "review"),
                   np.where(pf_ >= 0.5, "add", "not_ranged"))
    reason = np.select([(lab == "review") & (s_state == -1), lab == "review"],
                       ["near-tie (search flips it)", "parameter uncertainty"], "")
    return pd.DataFrame({"sku_id": skus, "in_current_range": base_L, "param_freq": pf_,
                         "search_freq": sf_, "label": lab, "review_reason": reason})


def score_under(model, ctx, stores, L, f) -> float:
    return evaluate(model, ctx.subset(stores), L, f)["profit"]


def _cluster_total(model, ctx, labels, Lc, Fc, cfg, seed):
    tot, ok = 0.0, True
    for c in np.unique(labels):
        try:
            tot += optimise_cluster(model, ctx, np.flatnonzero(labels == c), Lc, Fc, cfg,
                                    restarts=1, seed=seed)["solution"].profit
        except ValueError:
            ok = False
    return tot if ok else np.nan


def choose_clusters(model, ctx, Lc, Fc, formats: np.ndarray, cfg: Config) -> tuple[np.ndarray, pd.DataFrame]:
    o = cfg.section("optimise")
    seed = o["seed"]
    store_opt = _cluster_total(model, ctx, np.arange(len(ctx.store_ids)), Lc, Fc, cfg, seed)
    X = store_features(model, ctx)
    cands = {f"kmeans_k{k}": kmeans(X, k, seed) for k in o["k_candidates"]}
    cands["format"] = pd.factorize(formats)[0]
    rows = []
    for name, lab in cands.items():
        tot = _cluster_total(model, ctx, lab, Lc, Fc, cfg, seed)
        rows.append({"candidate": name, "n_clusters": int(len(np.unique(lab))), "gm_wk": tot,
                     "cost_of_clustering": store_opt - tot,
                     "cost_share": (store_opt - tot) / store_opt if np.isfinite(tot) else np.nan})
    res = pd.DataFrame(rows).sort_values(["n_clusters", "cost_of_clustering"])
    res["store_level_optimum"] = store_opt
    ok = res[res.cost_share <= o["clustering_tolerance"]]
    pick = (ok if len(ok) else res.dropna(subset=["cost_share"])).iloc[0].candidate
    res["chosen"] = res.candidate == pick
    return cands[pick], res.reset_index(drop=True)


def run(model, ctx, panel, events, cfg: Config, formats: np.ndarray, model_draws=(),
        true_model=None) -> dict:
    from .m06_incremental import current_planogram
    o = cfg.section("optimise")
    Lc, Fc = current_planogram(panel, model)
    labels, sweep = choose_clusters(model, ctx, Lc, Fc, formats, cfg)

    # extrapolation domain: how strong were the SKUs delisted historically?
    hist = events[events.event_type == "delist"].pre_units_per_inch_wk
    domain_max = float(hist.quantile(0.9)) if len(hist) else np.inf

    summaries, plans, labels_out, frontiers = [], [], [], []
    for c in np.unique(labels):
        mem = np.flatnonzero(labels == c)
        r = optimise_cluster(model, ctx, mem, Lc, Fc, cfg, restarts=o["ils_restarts"], seed=o["seed"])
        sol, stores = r["solution"], r["stores"]
        cid = f"C{c + 1}"

        # robustness: score current vs chosen under every parameter draw
        robust = []
        for md in model_draws:
            cur_d = evaluate(md, ctx.subset(stores), Lc[mem], Fc[mem])["profit"]
            robust.append(score_under(md, ctx, stores, sol.listed, sol.facings) - cur_d)
        robust = np.array(robust)

        # regret from estimation error (synthetic only)
        regret = {}
        if true_model is not None:
            t_opt = optimise_cluster(true_model, ctx, mem, Lc, Fc, cfg, restarts=o["ils_restarts"],
                                     seed=o["seed"])
            true_cur = evaluate(true_model, ctx.subset(stores), Lc[mem], Fc[mem])["profit"]
            true_of_est = score_under(true_model, ctx, stores, sol.listed, sol.facings)
            best_true = t_opt["solution"].profit
            regret = {"true_gm_current": true_cur, "true_gm_of_est_plan": true_of_est,
                      "true_gm_best_plan": best_true, "regret_gm_wk": best_true - true_of_est,
                      "uplift_captured_share": (true_of_est - true_cur) / (best_true - true_cur)
                      if best_true > true_cur else np.nan}

        summaries.append({
            "cluster": cid, "stores": ",".join(stores), "n_stores": len(stores),
            "shelf_in": float(ctx.subset(stores).capacity.min()),
            "range_current": int(r["baseline_listed"].sum()), "range_opt": int(sol.listed.sum()),
            "gm_current": r["current_profit"], "gm_same_range_reoptimised_facings": r["baseline_common_profit"],
            "gm_opt_predicted": sol.profit, "units_ratio": sol.units / r["current_units"],
            "uplift_pred": sol.profit - r["current_profit"],
            "uplift_p10": float(np.quantile(robust, 0.1)) if len(robust) else np.nan,
            "uplift_p50": float(np.quantile(robust, 0.5)) if len(robust) else np.nan,
            "uplift_p90": float(np.quantile(robust, 0.9)) if len(robust) else np.nan,
            **regret})

        cur_upi = (panel[panel.store_id.isin(stores)]
                   .assign(upi=lambda x: x.units / x.facing_width_in)   # units per inch of width
                   .groupby("sku_id").upi.mean())
        plan = pd.DataFrame({"cluster": cid, "sku_id": model.skus, "nest": model.nests,
                             "current": r["baseline_listed"], "listed": sol.listed,
                             "facings": sol.facings.astype(int)})
        plan["inches"] = plan.facings * ctx.width
        plan["delta_imputed_share"] = [model.delta.set_index(["store_id", "sku_id"]).loc[
            [(s, j) for s in stores]].imputed.mean() for j in model.skus]
        plan["units_per_inch_wk"] = plan.sku_id.map(cur_upi)
        plan["action"] = np.select([plan.current & ~plan.listed, ~plan.current & plan.listed,
                                    plan.listed], ["delist", "add", "retain"], "not_ranged")
        plan["flag"] = np.select(
            [(plan.action == "delist") & (plan.units_per_inch_wk > domain_max),
             (plan.action == "add") & (plan.delta_imputed_share > 0.5)],
            ["outside back-tested delist domain", "add relies on imputed appeal: trial first"], "")
        plans.append(plan)

        if len(model_draws):
            n = o["n_stability_draws"]
            lab = stability_labels(model, list(model_draws)[:n], ctx, mem, Lc, Fc, cfg,
                                   r["baseline_listed"], model.skus, o["seed"])
            labels_out.append(lab.assign(cluster=cid))
        fr = drop_path_frontier(r["optimiser"], sol, min_size=len(model.nest_names))
        frontiers.append(fr.assign(cluster=cid))

    return {"sweep": sweep, "labels": labels, "summary": pd.DataFrame(summaries),
            "plans": pd.concat(plans, ignore_index=True),
            "stability": pd.concat(labels_out, ignore_index=True) if labels_out else pd.DataFrame(),
            "frontier": pd.concat(frontiers, ignore_index=True)}
