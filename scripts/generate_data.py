"""
Synthetic CPG assortment dataset (Salty Snacks, one retailer).

Demand is a nested logit with known parameters, so every downstream
estimate (space elasticity, price elasticity, demand transfer) can be
checked against ground truth.

    V_ijt = a_j + b_price * ln(p_ijt) + g_space * ln(facings_ijt)
            + b_promo * promo_ijt + store_sku_taste_ij
    Nests = segments (need states). Outside option utility = 0.
    Units_ijt ~ Poisson(market_size_it * P_ijt)

Usage: python scripts/generate_data.py [raw_dir] [truth_dir]
Ground truth is written to a SEPARATE directory so the pipeline's loader
can never read it by accident.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
TRUTH = Path(sys.argv[2] if len(sys.argv) > 2 else "data/ground_truth")
RAW.mkdir(parents=True, exist_ok=True)
TRUTH.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(42)
N_STORES, N_WEEKS = 20, 52
RESET_WEEKS = [1, 18, 36]

TRUE = dict(b_price=-1.3, g_space=0.15, b_promo=0.35, lambda_nest=0.6,
            category_penetration=0.18)

# ---------------- Products ----------------
segments = ["Classic Potato", "Flavoured Potato", "Tortilla", "Better-For-You"]
brands = {"CrunchCo": 1.00, "Sunbite": 0.92, "Golden": 0.85, "Private Label": 0.70}
packs = {"Small 50g": (50, 0.45, 2.5), "Regular 150g": (150, 1.20, 4.0), "Family 300g": (300, 2.10, 6.0)}

rows, k = [], 1
for seg in segments:
    for brand, pidx in brands.items():
        for pack, (grams, base, width) in packs.items():
            if RNG.random() < 0.35 and brand != "CrunchCo":
                continue  # not every brand plays every pack in every segment
            seg_prem = {"Classic Potato": 1.0, "Flavoured Potato": 1.05,
                        "Tortilla": 1.10, "Better-For-You": 1.25}[seg]
            price = round(base * pidx * seg_prem * RNG.uniform(0.95, 1.05), 2)
            margin_pct = 0.22 if brand == "Private Label" else RNG.uniform(0.28, 0.38)
            rows.append(dict(sku_id=f"SKU{k:03d}", segment=seg, brand=brand,
                             pack_size=pack, grams=grams, facing_width_in=width,
                             base_price=price,
                             unit_cost=round(price * (1 - margin_pct), 2),
                             launch_week=1, is_private_label=int(brand == "Private Label")))
            k += 1
products = pd.DataFrame(rows)
new = products.sample(2, random_state=1).copy()
new["sku_id"] = [f"SKU{k:03d}", f"SKU{k+1:03d}"]
new["launch_week"] = 18
products = pd.concat([products, new], ignore_index=True)

brand_eff = {"CrunchCo": 0.6, "Sunbite": 0.3, "Golden": 0.0, "Private Label": -0.2}
seg_eff = {"Classic Potato": 0.4, "Flavoured Potato": 0.2, "Tortilla": 0.0, "Better-For-You": -0.3}
pack_eff = {"Small 50g": 0.5, "Regular 150g": 0.6, "Family 300g": 0.4}
products["alpha_true"] = (-4.0 + products.brand.map(brand_eff) + products.segment.map(seg_eff)
                          + products.pack_size.map(pack_eff) + RNG.normal(0, 0.25, len(products))
                          - TRUE["b_price"] * np.log(products.base_price))

# ---------------- Stores ----------------
fmt = RNG.choice(["Hyper", "Super", "Convenience"], N_STORES, p=[0.25, 0.5, 0.25])
shelf = {"Hyper": (14, 16), "Super": (9, 11), "Convenience": (5, 6)}
traffic = {"Hyper": 22000, "Super": 12000, "Convenience": 5000}
stores = pd.DataFrame(dict(
    store_id=[f"ST{i:02d}" for i in range(1, N_STORES + 1)],
    format=fmt,
    region=RNG.choice(["North", "South", "East", "West"], N_STORES),
    category_shelf_ft=[RNG.integers(*shelf[f], endpoint=True) for f in fmt],
    shelves_per_bay=5,
    price_index=np.round(RNG.uniform(0.96, 1.06, N_STORES), 3),
    affluence_index=np.round(RNG.normal(1, 0.15, N_STORES), 2),
))
stores["capacity_in"] = stores.category_shelf_ft * 12 * stores.shelves_per_bay

taste = {}
for _, s in stores.iterrows():
    for _, p in products.iterrows():
        tilt = 0.5 * (s.affluence_index - 1) * (p.segment == "Better-For-You") \
               - 0.5 * (s.affluence_index - 1) * (p.brand == "Private Label")
        taste[(s.store_id, p.sku_id)] = tilt + RNG.normal(0, 0.15)


def choice_probs(V, nests, lam):
    """Nested logit with outside option (utility 0)."""
    P = np.zeros_like(V)
    IV = {}
    for n in np.unique(nests):
        m = nests == n
        IV[n] = np.log(np.exp(V[m] / lam).sum())
    denom = 1 + sum(np.exp(lam * iv) for iv in IV.values())
    for n in IV:
        m = nests == n
        P[m] = np.exp(lam * IV[n]) / denom * np.exp(V[m] / lam - IV[n])
    return P


def build_planogram(store, listed, prev_units):
    """Integer facings filling capacity, roughly proportional to prior sales
    per inch (this is the endogeneity) plus planner noise."""
    pr = products.set_index("sku_id").loc[listed]
    w = pr.facing_width_in.values
    score = np.array([prev_units.get(s, np.nan) for s in listed], dtype=float)
    score = np.where(np.isnan(score), np.nanmedian(score) if np.isfinite(score).any() else 1, score)
    score = score ** 0.6 * RNG.lognormal(0, 0.35, len(listed))
    f = np.ones(len(listed), dtype=int) * (2 if store.format != "Convenience" else 1)
    cap = store.capacity_in
    while (f * w).sum() + w.min() <= cap:
        gain = score / f
        order = np.argsort(-gain)
        for j in order:
            if (f * w).sum() + w[j] <= cap and f[j] < 12:
                f[j] += 1
                break
        else:
            break
    return dict(zip(listed, f))


# ---------------- Simulate ----------------
footfall_rows, fact_rows, pog_rows = [], [], []
seasonality = 1 + 0.12 * np.sin(2 * np.pi * (np.arange(1, N_WEEKS + 1) - 20) / 52)

for _, s in stores.iterrows():
    n_range = {"Hyper": 0.95, "Super": 0.75, "Convenience": 0.45}[s.format]
    base_skus = products[products.launch_week == 1].sku_id.tolist()
    listed = sorted(RNG.choice(base_skus, int(round(n_range * len(base_skus))), replace=False))
    prev_units, facings = {}, {}
    for t in range(1, N_WEEKS + 1):
        if t in RESET_WEEKS:
            if t > 1:
                ranked = sorted(listed, key=lambda x: prev_units.get(x, 0))
                n_del = RNG.integers(1, 4)
                listed = [x for x in listed if x not in ranked[:n_del]]
                if t == 18 and s.format != "Convenience":
                    listed += products[products.launch_week == 18].sku_id.tolist()
                absent = [x for x in base_skus if x not in listed]
                if absent and RNG.random() < 0.5:
                    listed.append(RNG.choice(absent))
                listed = sorted(set(listed))
            facings = build_planogram(s, listed, prev_units)
            end = next((r - 1 for r in RESET_WEEKS if r > t), N_WEEKS)
            for sku, fc in facings.items():
                pog_rows.append(dict(store_id=s.store_id, sku_id=sku, week_from=t,
                                     week_to=end, facings=fc))
            prev_units = {}

        ff = int(traffic[s.format] * seasonality[t - 1] * RNG.lognormal(0, 0.05))
        footfall_rows.append(dict(store_id=s.store_id, week=t, footfall=ff))
        M = ff * TRUE["category_penetration"]

        pr = products.set_index("sku_id").loc[listed]
        promo = (RNG.random(len(listed)) < 0.10).astype(int)
        disc = np.where(promo == 1, RNG.uniform(0.15, 0.30, len(listed)), 0)
        price = np.round(pr.base_price.values * s.price_index * (1 - disc)
                         * RNG.normal(1, 0.015, len(listed)), 2)
        f = np.array([facings[x] for x in listed])
        V = (pr.alpha_true.values + TRUE["b_price"] * np.log(price)
             + TRUE["g_space"] * np.log(f) + TRUE["b_promo"] * promo
             + np.array([taste[(s.store_id, x)] for x in listed]))
        P = choice_probs(V, pr.segment.values, TRUE["lambda_nest"])
        units = RNG.poisson(M * P)
        for j, sku in enumerate(listed):
            fact_rows.append(dict(store_id=s.store_id, sku_id=sku, week=t,
                                  facings=f[j], price=price[j], promo_flag=promo[j],
                                  units=units[j], revenue=round(units[j] * price[j], 2)))
            prev_units[sku] = prev_units.get(sku, 0) + units[j] / pr.facing_width_in.values[j]

products.drop(columns="alpha_true").to_csv(RAW / "dim_product.csv", index=False)
stores.to_csv(RAW / "dim_store.csv", index=False)
pd.DataFrame(footfall_rows).to_csv(RAW / "fact_store_week.csv", index=False)
pd.DataFrame(pog_rows).to_csv(RAW / "fact_planogram.csv", index=False)
pd.DataFrame(fact_rows).to_csv(RAW / "fact_sales_store_sku_week.csv", index=False)

gt = dict(TRUE, note=("Utility-scale params. Implied own elasticity "
                      "~ coef*(1/lam - (1/lam-1)*P(j|nest) - P_j)."),
          alpha_true=products.set_index("sku_id").alpha_true.round(4).to_dict(),
          taste_true={f"{s}|{j}": round(v, 4) for (s, j), v in taste.items()})
json.dump(gt, open(TRUTH / "ground_truth.json", "w"), indent=2)
print(len(products), "SKUs |", len(stores), "stores |", len(fact_rows), "fact rows")
