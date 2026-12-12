"""Nested logit core: the single demand engine used by modules 05-08.

Supports 2-level (nest only) and 3-level (category -> nest -> SKU) nesting.

Utility (DGP scale):   V_sj = delta_sj + beta*ln p_sj + gamma*ln f_sj + beta_promo*promo_sj

2-level shares: P_sj = P(nest) * P(j | nest), outside option utility 0
3-level shares: P_sj = P(cat) * P(nest | cat) * P(j | nest), outside option utility 0

Berry inversion (2-level):
  ln s_j - ln s_0 = V_j + (1 - lambda) * ln s_{j|n}

Berry inversion (3-level):
  ln s_j - ln s_0 = V_j + (1 - lam_nest) * ln s_{j|n} + (lam_nest - lam_cat) * ln s_{n|c}

Everything is vectorised over an (S x J) grid: S "markets" (stores, or
store-weeks) by J SKUs, with a boolean mask for what is listed.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# Core math: 2-level (backward compatible)
# --------------------------------------------------------------------------
def nl_probs(V: np.ndarray, mask: np.ndarray, onehot: np.ndarray, lam: float):
    """Nested logit choice probabilities (2-level).

    V      (S, J) utilities
    mask   (S, J) bool, listed
    onehot (J, N) nest membership
    Returns P (S, J), P_cond (S, J) = P(j | nest), P_nest (S, N).
    """
    EV = np.where(mask, np.exp(np.where(mask, V, 0.0) / lam), 0.0)
    Dn = EV @ onehot                                   # (S, N) within-nest sums
    nest_term = np.where(Dn > 0, Dn ** lam, 0.0)       # exp(lam * IV_n)
    D = 1.0 + nest_term.sum(axis=1, keepdims=True)
    P_nest = nest_term / D
    Dn_j = Dn @ onehot.T                               # (S, J) own-nest sum
    P_cond = np.where(mask, EV / np.where(Dn_j > 0, Dn_j, 1.0), 0.0)
    P = P_cond * (P_nest @ onehot.T)
    return P, P_cond, P_nest


# --------------------------------------------------------------------------
# Core math: 3-level (category -> nest -> SKU)
# --------------------------------------------------------------------------
def nl3_probs(V: np.ndarray, mask: np.ndarray, onehot_nest: np.ndarray,
              onehot_cat_nest: np.ndarray, lam_nest: float, lam_cat: float):
    """3-level nested logit choice probabilities.

    V              (S, J) utilities
    mask           (S, J) bool, listed
    onehot_nest    (J, N) nest membership
    onehot_cat_nest (N, C) which nest belongs to which category
    lam_nest       within-nest dissimilarity (higher = more substitutable)
    lam_cat        within-category dissimilarity (lower = more differentiated categories)
    Constraint: 0 < lam_cat <= lam_nest <= 1

    Returns P (S,J), P_j_n (S,J), P_nest (S,N), P_cat (S,C).
    """
    # Level 3->2: P(j|nest)
    EV = np.where(mask, np.exp(np.where(mask, V, 0.0) / lam_nest), 0.0)
    Dn = EV @ onehot_nest                             # (S, N) within-nest sums
    Dn_j = Dn @ onehot_nest.T                         # (S, J) own-nest sum
    P_j_n = np.where(mask, EV / np.where(Dn_j > 0, Dn_j, 1.0), 0.0)

    # Level 2->1: P(nest|category)
    ratio = lam_nest / lam_cat
    nest_term = np.where(Dn > 0, Dn ** ratio, 0.0)   # (S, N)
    Dc = nest_term @ onehot_cat_nest                   # (S, C) within-category sums
    Dc_n = Dc @ onehot_cat_nest.T                      # (S, N) own-category sum
    P_n_c = np.where(Dn > 0, nest_term / np.where(Dc_n > 0, Dc_n, 1.0), 0.0)

    # Level 1->0: P(category)
    cat_term = np.where(Dc > 0, Dc ** lam_cat, 0.0)   # (S, C)
    D0 = 1.0 + cat_term.sum(axis=1, keepdims=True)
    P_cat = cat_term / D0

    # Compose marginals
    P_nest = P_n_c * (P_cat @ onehot_cat_nest.T)      # (S, N) marginal
    P = P_j_n * (P_nest @ onehot_nest.T)              # (S, J) marginal

    return P, P_j_n, P_nest, P_cat


def profit_gradient(P, P_cond, margin, M, onehot, lam):
    """d(profit)/dV_sj — works for the bottom nest level in both 2- and 3-level.

    For the 3-level model this is an approximation that treats the category
    share as locally constant (accurate when category-level changes are small,
    which is the case for marginal facing changes within greedy_facings).
    """
    mP = margin * P
    nest_mP = (mP @ onehot) @ onehot.T
    tot_mP = mP.sum(axis=1, keepdims=True)
    g = mP / lam - ((1 - lam) / lam) * P_cond * nest_mP - P * tot_mP
    return M[:, None] * g


# --------------------------------------------------------------------------
# Model object
# --------------------------------------------------------------------------
@dataclass
class NestedLogitModel:
    beta_price: float
    gamma_space: float
    beta_promo: float
    lam: float                             # lambda_nest
    skus: list[str]
    nests: list[str]                       # nest label per SKU (aligned with skus)
    delta: pd.DataFrame                    # store_id, sku_id, delta, imputed
    lam_cat: float | None = None           # lambda_category (None => 2-level model)
    categories: list[str] | None = None    # category label per SKU (None => 2-level)
    meta: dict = field(default_factory=dict)

    @property
    def is_3level(self) -> bool:
        return self.lam_cat is not None and self.categories is not None

    def __post_init__(self):
        self.sku_idx = {s: i for i, s in enumerate(self.skus)}
        self.nest_names = sorted(set(self.nests))
        n_idx = {n: i for i, n in enumerate(self.nest_names)}
        self.onehot = np.zeros((len(self.skus), len(self.nest_names)))
        for j, n in enumerate(self.nests):
            self.onehot[j, n_idx[n]] = 1.0

        # 3-level structures
        if self.is_3level:
            self.cat_names = sorted(set(self.categories))
            c_idx = {c: i for i, c in enumerate(self.cat_names)}
            self.cat_idx_of_sku = np.array([c_idx[c] for c in self.categories])
            # Build nest->category mapping (each nest belongs to one category)
            nest_to_cat = {}
            for j, (n, c) in enumerate(zip(self.nests, self.categories)):
                nest_to_cat[n] = c
            self.onehot_cat_nest = np.zeros((len(self.nest_names), len(self.cat_names)))
            for n in self.nest_names:
                self.onehot_cat_nest[n_idx[n], c_idx[nest_to_cat[n]]] = 1.0
        else:
            self.cat_names = None
            self.onehot_cat_nest = None

        d = self.delta.pivot(index="store_id", columns="sku_id", values="delta")
        self.stores = list(d.index)
        self.delta_mat = d.reindex(columns=self.skus).to_numpy()   # (S_all, J)
        self.store_idx = {s: i for i, s in enumerate(self.stores)}

    # -- utilities ---------------------------------------------------------
    def utility(self, store_ids, price, facings, promo):
        rows = [self.store_idx[s] for s in store_ids]
        with np.errstate(divide="ignore", invalid="ignore"):
            return (self.delta_mat[rows] + self.beta_price * np.log(price)
                    + self.gamma_space * np.log(np.maximum(facings, 1e-9))
                    + self.beta_promo * promo)

    def probs(self, store_ids, price, facings, promo, mask):
        V = self.utility(store_ids, price, facings, promo)
        valid = mask & np.isfinite(V)
        if self.is_3level:
            P, Pc, Pn, Pcat = nl3_probs(V, valid, self.onehot,
                                         self.onehot_cat_nest, self.lam, self.lam_cat)
            return P, Pc, Pn  # Pc = P(j|nest), Pn = P(nest) marginal — same interface
        return nl_probs(V, valid, self.onehot, self.lam)

    def probs_full(self, store_ids, price, facings, promo, mask):
        """Full 3-level output: P, P_j_n, P_nest, P_cat."""
        V = self.utility(store_ids, price, facings, promo)
        valid = mask & np.isfinite(V)
        if self.is_3level:
            return nl3_probs(V, valid, self.onehot, self.onehot_cat_nest, self.lam, self.lam_cat)
        P, Pc, Pn = nl_probs(V, valid, self.onehot, self.lam)
        return P, Pc, Pn, None

    def with_params(self, **kw) -> "NestedLogitModel":
        d = {k: getattr(self, k) for k in
             ["beta_price", "gamma_space", "beta_promo", "lam", "skus", "nests",
              "delta", "lam_cat", "categories", "meta"]}
        d.update(kw)
        return NestedLogitModel(**d)

    # -- persistence -------------------------------------------------------
    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        params = {
            "beta_price": self.beta_price, "gamma_space": self.gamma_space,
            "beta_promo": self.beta_promo, "lam": self.lam,
            "skus": self.skus, "nests": self.nests, "meta": self.meta,
        }
        if self.is_3level:
            params["lam_cat"] = self.lam_cat
            params["categories"] = self.categories
        (path / "params.json").write_text(json.dumps(params, indent=2, default=str))
        self.delta.to_csv(path / "delta.csv", index=False)

    @classmethod
    def load(cls, path: Path) -> "NestedLogitModel":
        path = Path(path)
        p = json.loads((path / "params.json").read_text())
        return cls(delta=pd.read_csv(path / "delta.csv"), **p)


# --------------------------------------------------------------------------
# Scenario helpers
# --------------------------------------------------------------------------
@dataclass
class StoreContext:
    """Steady-state conditions for scenario evaluation (no promo, base price)."""
    store_ids: list[str]
    price: np.ndarray        # (S, J) regular shelf price
    unit_cost: np.ndarray    # (J,)
    width: np.ndarray        # (J,)
    M: np.ndarray            # (S,) weekly market size
    capacity: np.ndarray     # (S,) inches

    @property
    def margin(self) -> np.ndarray:
        return self.price - self.unit_cost[None, :]

    def subset(self, store_ids) -> "StoreContext":
        idx = [self.store_ids.index(s) for s in store_ids]
        return StoreContext(list(store_ids), self.price[idx], self.unit_cost, self.width,
                            self.M[idx], self.capacity[idx])


def build_context(model: NestedLogitModel, product: pd.DataFrame, store: pd.DataFrame,
                  panel: pd.DataFrame) -> StoreContext:
    pr = product.set_index("sku_id").loc[model.skus]
    st = store.set_index("store_id").loc[model.stores]
    price = st.price_index.to_numpy()[:, None] * pr.base_price.to_numpy()[None, :]
    M = (panel.groupby(["store_id", "week"]).market_size.first()
              .groupby("store_id").mean().reindex(model.stores).to_numpy())
    return StoreContext(list(model.stores), price, pr.unit_cost.to_numpy(),
                        pr.facing_width_in.to_numpy(), M, st.capacity_in.to_numpy(dtype=float))


def evaluate(model: NestedLogitModel, ctx: StoreContext, listed: np.ndarray,
             facings: np.ndarray) -> dict:
    S = len(ctx.store_ids)
    listed = np.broadcast_to(listed, (S, len(model.skus)))
    facings = np.broadcast_to(facings, (S, len(model.skus))).astype(float)
    promo = np.zeros_like(facings)
    P, Pc, Pn = model.probs(ctx.store_ids, ctx.price, np.where(listed, facings, 1.0), promo, listed)
    units = ctx.M[:, None] * P
    gm = units * ctx.margin
    return {"P": P, "P_cond": Pc, "units": units, "gm": gm,
            "profit": gm.sum(), "cat_units": units.sum(), "profit_by_store": gm.sum(axis=1),
            "units_by_store": units.sum(axis=1)}


def greedy_facings(model: NestedLogitModel, ctx: StoreContext, listed: np.ndarray,
                   f_min: int = 1, f_max: int = 12, f_start: np.ndarray | None = None) -> np.ndarray:
    """Fill the shelf facing by facing where marginal profit per inch is highest."""
    J = len(model.skus)
    listed = np.asarray(listed, bool)
    f = np.where(listed, f_min, 0).astype(float) if f_start is None else f_start.astype(float).copy()
    cap = ctx.capacity.min()
    used = (f * ctx.width).sum()
    if used > cap + 1e-9:
        return None
    mask = np.broadcast_to(listed, (len(ctx.store_ids), J))
    promo = np.zeros((len(ctx.store_ids), J))
    while True:
        room = cap - used
        cand = listed & (f < f_max) & (ctx.width <= room + 1e-9)
        if not cand.any():
            break
        P, Pc, _ = model.probs(ctx.store_ids, ctx.price, np.broadcast_to(np.maximum(f, 1), mask.shape),
                               promo, mask)
        g = profit_gradient(P, Pc, ctx.margin, ctx.M, model.onehot, model.lam).sum(axis=0)
        gain = np.where(cand, g * model.gamma_space * np.log((f + 1) / np.maximum(f, 1)) / ctx.width,
                        -np.inf)
        j = int(np.argmax(gain))
        if gain[j] <= 0:
            break
        f[j] += 1
        used += ctx.width[j]
    return f


# --------------------------------------------------------------------------
# Panel-level prediction (store-week markets)
# --------------------------------------------------------------------------
def panel_probs(model: NestedLogitModel, df: pd.DataFrame) -> pd.DataFrame:
    """Predicted P, P_cond and units for each row of a store x SKU x week frame."""
    mk = df[["store_id", "week"]].drop_duplicates().reset_index(drop=True)
    mk["m"] = np.arange(len(mk))
    d = df.merge(mk, on=["store_id", "week"])
    S, J = len(mk), len(model.skus)
    jj = d.sku_id.map(model.sku_idx).to_numpy()
    mm = d.m.to_numpy()
    price = np.ones((S, J)); fac = np.ones((S, J)); promo = np.zeros((S, J))
    mask = np.zeros((S, J), bool)
    price[mm, jj] = d.price; fac[mm, jj] = d.facings; promo[mm, jj] = d.promo_flag; mask[mm, jj] = True
    P, Pc, _ = model.probs(mk.store_id.tolist(), price, fac, promo, mask)
    out = df.copy()
    out["p_hat"] = P[mm, jj]
    out["p_cond_hat"] = Pc[mm, jj]
    out["units_hat"] = out.p_hat * out.market_size
    return out
