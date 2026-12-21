"""Slotting policies and the simulated annealing optimiser.

Travel model (return routing): the picker starts at the depot on the
front cross-aisle, walks along the front to each aisle the order
touches, goes up that aisle to the furthest pick and returns to the
front. Distance is therefore the horizontal span covered on the front
cross-aisle plus twice the furthest pick depth in each visited aisle.

Optimisation uses a faster proxy objective, a quadratic assignment
form: velocity cost (pick frequency times slot distance from depot)
plus an affinity cost (how often two SKUs are ordered together times
the distance between their slots). Policies are then judged on the
true simulated travel over held-out orders, not on the proxy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def slot_distance_from_depot(slots: pd.DataFrame) -> np.ndarray:
    return (slots["x_m"].abs() + slots["y_m"]).to_numpy().copy()


def feasible(skus: pd.DataFrame, slots: pd.DataFrame,
             assignment: np.ndarray) -> bool:
    """Heavy SKUs must sit on the ground level (level 0)."""
    levels = slots["level"].to_numpy()[assignment]
    heavy = skus["heavy"].to_numpy().copy()
    return bool(np.all(levels[heavy] == 0))


def random_assignment(rng, skus, slots) -> np.ndarray:
    """Random feasible assignment: heavy SKUs into ground slots first."""
    n = len(skus)
    assignment = np.empty(n, dtype=int)
    ground = slots.index[slots["level"] == 0].to_numpy().copy()
    upper = slots.index[slots["level"] == 1].to_numpy().copy()
    heavy = skus.index[skus["heavy"]].to_numpy().copy()
    light = skus.index[~skus["heavy"]].to_numpy().copy()
    rng.shuffle(ground)
    rng.shuffle(upper)
    assignment[heavy] = ground[: len(heavy)]
    remaining = np.concatenate([ground[len(heavy):], upper])
    rng.shuffle(remaining)
    assignment[light] = remaining
    return assignment


def abc_assignment(skus, slots) -> np.ndarray:
    """Velocity slotting: most-picked SKU gets the slot nearest the
    depot, respecting the heavy-item ground-level rule."""
    order = skus.sort_values(
        "pick_probability", ascending=False
    ).index.to_numpy().copy()
    dist = slot_distance_from_depot(slots)
    ground_sorted = sorted(
        slots.index[slots["level"] == 0], key=lambda s: dist[s]
    )
    all_sorted = sorted(slots.index, key=lambda s: dist[s])
    assignment = np.empty(len(skus), dtype=int)
    used: set[int] = set()
    # Heavy SKUs first, in velocity order, into nearest ground slots.
    for sku in order:
        if skus.at[sku, "heavy"]:
            slot = next(s for s in ground_sorted if s not in used)
            assignment[sku] = slot
            used.add(slot)
    for sku in order:
        if not skus.at[sku, "heavy"]:
            slot = next(s for s in all_sorted if s not in used)
            assignment[sku] = slot
            used.add(slot)
    return assignment


def affinity_matrix(orders, n_skus: int) -> np.ndarray:
    """Co-pick counts: entry (i, j) counts orders containing both."""
    aff = np.zeros((n_skus, n_skus))
    for order in orders:
        idx = np.array(order)
        aff[np.ix_(idx, idx)] += 1
    np.fill_diagonal(aff, 0)
    return aff / max(len(orders), 1)


def proxy_objective(assignment, skus, slots, affinity,
                    affinity_weight: float = 1.0,
                    aisle_weight: float = 1.0,
                    bay_weight: float = 1.0) -> float:
    dist = slot_distance_from_depot(slots)
    velocity = float(
        np.sum(skus["pick_probability"].to_numpy() * dist[assignment])
    )
    coords = slots[["x_m", "y_m"]].to_numpy()[assignment]
    # Manhattan distance between every pair of occupied slots.
    # A co-pick in a different aisle forces a separate aisle trip,
    # while a co-pick deeper in the same aisle is almost free once
    # the picker is there. aisle_weight and bay_weight encode that.
    pair = (
        aisle_weight * np.abs(coords[:, None, 0] - coords[None, :, 0])
        + bay_weight * np.abs(coords[:, None, 1] - coords[None, :, 1])
    )
    affinity_cost = float(np.sum(affinity * pair)) / 2.0
    return velocity + affinity_weight * affinity_cost


def simulated_annealing(start, skus, slots, affinity,
                        affinity_weight: float = 1.0,
                        aisle_weight: float = 1.0,
                        bay_weight: float = 1.0,
                        iterations: int = 30000, seed: int = 42,
                        t_start: float = 0.05, t_end: float = 0.002):
    """Swap-based simulated annealing on the proxy objective.

    A swap is only proposed when both SKUs stay feasible (heavy items
    remain on the ground level). The delta is computed from the two
    swapped rows only, so each iteration is O(n) not O(n^2).
    """
    rng = np.random.default_rng(seed)
    n = len(skus)
    dist = slot_distance_from_depot(slots)
    coords = slots[["x_m", "y_m"]].to_numpy().copy()
    pick_p = skus["pick_probability"].to_numpy().copy()
    heavy = skus["heavy"].to_numpy().copy()
    levels = slots["level"].to_numpy().copy()

    assignment = start.copy()
    # slot_of_sku positions, kept in sync for delta maths.
    pos = coords[assignment].copy()

    def pair_dist(a_pos, all_pos):
        return (aisle_weight * np.abs(all_pos[:, 0] - a_pos[0])
                + bay_weight * np.abs(all_pos[:, 1] - a_pos[1]))

    current = proxy_objective(
        assignment, skus, slots, affinity, affinity_weight,
        aisle_weight, bay_weight,
    )
    best = assignment.copy()
    best_value = current
    history = [current]
    history_step = max(1, iterations // 200)
    accepted = 0
    for it in range(iterations):
        frac = it / max(iterations - 1, 1)
        temp = t_start * (t_end / t_start) ** frac
        i, j = rng.integers(0, n, size=2)
        if i == j:
            continue
        slot_i, slot_j = assignment[i], assignment[j]
        # Feasibility after the swap.
        if heavy[i] and levels[slot_j] != 0:
            continue
        if heavy[j] and levels[slot_i] != 0:
            continue
        # Delta: velocity part.
        delta = pick_p[i] * (dist[slot_j] - dist[slot_i]) + pick_p[j] * (
            dist[slot_i] - dist[slot_j]
        )
        # Delta: affinity part for rows i and j (excluding i-j pair,
        # whose distance is unchanged by the swap).
        d_i_old = pair_dist(pos[i], pos)
        d_i_new = pair_dist(pos[j], pos)
        d_j_old = pair_dist(pos[j], pos)
        d_j_new = pair_dist(pos[i], pos)
        aff_delta = float(
            np.sum(affinity[i] * (d_i_new - d_i_old))
            + np.sum(affinity[j] * (d_j_new - d_j_old))
        )
        # The k=i and k=j terms above compare a swapped position
        # against itself, adding a spurious -2 * affinity[i, j] *
        # distance(i, j). The i-j distance does not change in a swap,
        # so add that term back.
        d_ij = (aisle_weight * abs(pos[i][0] - pos[j][0])
                + bay_weight * abs(pos[i][1] - pos[j][1]))
        aff_delta += 2.0 * affinity[i, j] * d_ij
        # The i-j term appears in both rows; its true change is zero,
        # and the expression above already nets to zero for it.
        # The full objective halves the symmetric pair sum. Each
        # affected pair appears twice in that sum, so the two row
        # deltas together already equal the objective delta exactly.
        delta += affinity_weight * aff_delta
        if delta <= 0 or rng.random() < np.exp(-delta / temp):
            assignment[i], assignment[j] = slot_j, slot_i
            pos[i], pos[j] = pos[j].copy(), pos[i].copy()
            current += delta
            accepted += 1
            if current < best_value:
                best_value = current
                best = assignment.copy()
        if (it + 1) % history_step == 0:
            history.append(best_value)
    info = {
        "iterations": iterations,
        "accepted_swaps": accepted,
        "proxy_start": history[0],
        "proxy_best": best_value,
        "history": history,
        "history_step": history_step,
    }
    return best, info


def order_travel(order, assignment, slots) -> float:
    """Return-routing travel distance in metres for one order."""
    if not order:
        return 0.0
    slot_rows = slots.iloc[assignment[np.array(order)]]
    # Horizontal: front cross-aisle span from depot (x=0) covering all
    # visited aisles and returning to the depot.
    xs = slot_rows["x_m"].to_numpy().copy()
    horizontal = 2.0 * max(abs(xs.min()), abs(xs.max())) if len(xs) else 0.0
    # Vertical: in each visited aisle, go to the furthest pick and back.
    furthest = slot_rows.groupby("aisle")["y_m"].max()
    vertical = float(2.0 * furthest.sum())
    return float(horizontal + vertical)


def evaluate(assignment, orders, slots) -> dict:
    travels = np.array(
        [order_travel(order, assignment, slots) for order in orders]
    )
    lines = np.array([len(o) for o in orders], dtype=float)
    slot_rows = slots.iloc[assignment]
    return {
        "mean_travel_m": float(travels.mean()),
        "median_travel_m": float(np.median(travels)),
        "p90_travel_m": float(np.percentile(travels, 90)),
        "mean_lines": float(lines.mean()),
        "travel_per_line_m": float(travels.sum() / lines.sum()),
        "travels": travels,
    }


def aisle_pick_shares(assignment, orders, slots) -> np.ndarray:
    """Share of all picks landing in each aisle (congestion proxy)."""
    aisle_of_sku = slots["aisle"].to_numpy()[assignment]
    counts = np.zeros(slots["aisle"].nunique())
    for order in orders:
        for sku in order:
            counts[aisle_of_sku[sku]] += 1
    return counts / counts.sum()
