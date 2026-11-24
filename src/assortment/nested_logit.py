"""Nested logit core: the single demand engine used by modules 05-08.

Utility (DGP scale):   V_sj = delta_sj + beta*ln p_sj + gamma*ln f_sj + beta_promo*promo_sj
Shares:                P_sj = P(nest) * P(j | nest), outside option utility 0
Berry inversion:       ln s_j - ln s_0 = V_j + (1 - lambda) * ln s_{j|n}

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
# Core math
# --------------------------------------------------------------------------
def nl_probs(V: np.ndarray, mask: np.ndarray, onehot: np.ndarray, lam: float):
    """Nested logit choice probabilities.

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


def profit_gradient(P, P_cond, margin, M, onehot, lam):
    """d(profit)/dV_sj for profit = sum_s M_s sum_j m_sj P_sj.

    dP_k/dV_j = P_j[1/lam - (1-lam)/lam P_j|n - P_j]      k = j
              = -P_k[(1-lam)/lam P_j|n + P_j]              k != j, same nest
              = -P_k P_j                                   k in another nest
    """
    mP = margin * P
    nest_mP = (mP @ onehot) @ onehot.T                 # sum_{k in n(j)} m_k P_k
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
    lam: float
    skus: list[str]
    nests: list[str]                       # nest label per SKU (aligned with skus)
    delta: pd.DataFrame                    # store_id, sku_id, delta, imputed
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.sku_idx = {s: i for i, s in enumerate(self.skus)}
        self.nest_names = sorted(set(self.nests))
        n_idx = {n: i for i, n in enumerate(self.nest_names)}
        self.onehot = np.zeros((len(self.skus), len(self.nest_names)))
        for j, n in enumerate(self.nests):
            self.onehot[j, n_idx[n]] = 1.0
        d = self.delta.pivot(index="store_id", columns="sku_id", values="delta")
        self.stores = list(d.index)
        self.delta_mat = d.reindex(columns=self.skus).to_numpy()   # (S_all, J)
        self.store_idx = {s: i for i, s in enumerate(self.stores)}

    # -- utilities ---------------------------------------------------------
    def utility(self, store_ids, price, facings, promo):
        """price/facings/promo: (S, J) arrays aligned with self.skus."""
        rows = [self.store_idx[s] for s in store_ids]
        with np.errstate(divide="ignore", invalid="ignore"):
            return (self.delta_mat[rows] + self.beta_price * np.log(price)
                    + self.gamma_space * np.log(np.maximum(facings, 1e-9))
                    + self.beta_promo * promo)

    def probs(self, store_ids, price, facings, promo, mask):
        V = self.utility(store_ids, price, facings, promo)
        return nl_probs(V, mask & np.isfinite(V), self.onehot, self.lam)

    def with_params(self, **kw) -> "NestedLogitModel":
        d = {k: getattr(self, k) for k in
             ["beta_price", "gamma_space", "beta_promo", "lam", "skus", "nests", "delta", "meta"]}
        d.update(kw)
        return NestedLogitModel(**d)

    # -- persistence -------------------------------------------------------
    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "params.json").write_text(json.dumps({
            "beta_price": self.beta_price, "gamma_space": self.gamma_space,
            "beta_promo": self.beta_promo, "lam": self.lam,
            "skus": self.skus, "nests": self.nests, "meta": self.meta}, indent=2, default=str))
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
    """listed (S, J) bool or (J,) bool shared; facings same shape. Weekly outcomes."""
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
    """Fill the shelf facing by facing where marginal profit per inch is highest.

    One planogram for all stores in ctx (a cluster): facings are common, the
    gradient is summed across member stores, capacity is the smallest store.
    Uses the analytic gradient: dProfit ~ g_j * gamma * ln((f+1)/f).
    """
    J = len(model.skus)
    listed = np.asarray(listed, bool)
    f = np.where(listed, f_min, 0).astype(float) if f_start is None else f_start.astype(float).copy()
    cap = ctx.capacity.min()
    used = (f * ctx.width).sum()
    if used > cap + 1e-9:
        return None  # infeasible: minimum facings do not fit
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
    """Predicted P, P_cond and units for each row of a store x SKU x week frame.

    Requires columns store_id, week, sku_id, price, facings, promo_flag, market_size.
    """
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
