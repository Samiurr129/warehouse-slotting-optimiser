"""Synthetic warehouse, SKU and order generation.

Everything here is simulated with a fixed seed. No real warehouse,
customer or order is represented. The assumptions are stated in the
README so the results can be read honestly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 42
N_AISLES = 12
BAYS_PER_AISLE = 10
LEVELS = 2  # 0 = ground (heavy items), 1 = upper
AISLE_SPACING_M = 3.0
BAY_DEPTH_M = 1.5
FRONT_GAP_M = 2.0
FAMILIES = [
    "Beverages", "Snacks", "Canned goods", "Household", "Personal care",
    "Pet supplies", "Frozen", "Bakery", "Cleaning", "Baby", "Health",
    "Stationery",
]


def make_slots() -> pd.DataFrame:
    """One row per storage slot with its floor coordinates."""
    rows = []
    slot = 0
    for aisle in range(N_AISLES):
        for bay in range(BAYS_PER_AISLE):
            for level in range(LEVELS):
                rows.append(
                    {
                        "slot": slot,
                        "aisle": aisle,
                        "bay": bay,
                        "level": level,
                        # Depot sits at the centre of the front cross-aisle.
                        "x_m": (aisle - (N_AISLES - 1) / 2) * AISLE_SPACING_M,
                        "y_m": FRONT_GAP_M + bay * BAY_DEPTH_M,
                    }
                )
                slot += 1
    return pd.DataFrame(rows)


def make_skus(rng: np.random.Generator) -> pd.DataFrame:
    """240 SKUs: 20 per family, Zipf-like popularity within family."""
    rows = []
    sku = 0
    for fam_idx, family in enumerate(FAMILIES):
        # Family popularity varies so some families dominate picks.
        family_weight = rng.uniform(0.5, 1.8)
        for rank in range(20):
            popularity = family_weight / (rank + 1) ** 0.9
            popularity *= rng.lognormal(mean=0.0, sigma=0.35)
            weight = float(rng.lognormal(mean=1.2, sigma=0.9))  # kg
            rows.append(
                {
                    "sku": sku,
                    "sku_code": f"SKU-{sku:03d}",
                    "family": family,
                    "family_idx": fam_idx,
                    "popularity": popularity,
                    "weight_kg": round(weight, 2),
                    "heavy": weight > 12.0,
                    "cube_litres": round(float(rng.uniform(2, 45)), 1),
                }
            )
            sku += 1
    df = pd.DataFrame(rows)
    df["pick_probability"] = df["popularity"] / df["popularity"].sum()
    return df


def make_orders(
    rng: np.random.Generator, skus: pd.DataFrame, n_orders: int
) -> list[list[int]]:
    """Orders with family affinity: a basket draws 1 to 3 anchor
    families, then most lines come from those families. This is what
    makes co-location valuable, beyond raw velocity."""
    fam_probs = (
        skus.groupby("family_idx")["popularity"].sum().to_numpy()
    )
    fam_probs = fam_probs / fam_probs.sum()
    sku_probs_by_family = []
    skus_by_family = []
    for fam_idx in range(len(FAMILIES)):
        part = skus[skus["family_idx"] == fam_idx]
        p = part["popularity"].to_numpy()
        sku_probs_by_family.append(p / p.sum())
        skus_by_family.append(part["sku"].to_numpy())

    orders: list[list[int]] = []
    for _ in range(n_orders):
        basket = int(np.clip(rng.poisson(7) + 1, 1, 18))
        n_anchors = int(rng.integers(1, 4))
        anchors = rng.choice(
            len(FAMILIES), size=n_anchors, replace=False, p=fam_probs
        )
        lines: set[int] = set()
        attempts = 0
        while len(lines) < basket and attempts < basket * 20:
            attempts += 1
            if rng.random() < 0.8:
                fam = int(rng.choice(anchors))
            else:
                fam = int(rng.choice(len(FAMILIES), p=fam_probs))
            sku = int(
                rng.choice(skus_by_family[fam], p=sku_probs_by_family[fam])
            )
            lines.add(sku)
        orders.append(sorted(lines))
    return orders


def generate(seed: int = SEED):
    """Return slots, skus, train orders and held-out test orders."""
    rng = np.random.default_rng(seed)
    slots = make_slots()
    skus = make_skus(rng)
    train_orders = make_orders(rng, skus, 3000)
    test_orders = make_orders(rng, skus, 3000)
    return slots, skus, train_orders, test_orders
