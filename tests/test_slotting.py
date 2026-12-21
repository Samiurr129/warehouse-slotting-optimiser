"""Tests: hand-checked travel, feasibility, delta correctness,
reproducibility and that optimisation beats the ABC baseline."""
import numpy as np
import pytest

from src.data import generate
from src.slotting import (
    abc_assignment,
    affinity_matrix,
    evaluate,
    feasible,
    order_travel,
    proxy_objective,
    random_assignment,
    simulated_annealing,
)


@pytest.fixture(scope="module")
def data():
    return generate(42)


def test_sizes(data):
    slots, skus, train, test = data
    assert len(slots) == len(skus) == 240
    assert len(train) == len(test) == 3000


def test_travel_by_hand(data):
    slots, skus, _, _ = data
    # Put SKU 0 in aisle 0 (x = -16.5 m), bay 0 (y = 2 m), level 0.
    # Put SKU 1 in aisle 11 (x = +16.5 m), bay 9 (y = 15.5 m), level 0.
    assignment = np.arange(240)
    slot_a = slots[(slots.aisle == 0) & (slots.bay == 0)
                   & (slots.level == 0)].index[0]
    slot_b = slots[(slots.aisle == 11) & (slots.bay == 9)
                   & (slots.level == 0)].index[0]
    assignment[0], assignment[1] = slot_a, slot_b
    # Horizontal: 2 * 16.5 = 33. Vertical: 2*2 + 2*15.5 = 35.
    assert order_travel([0, 1], assignment, slots) == pytest.approx(68.0)
    # Single pick in the centre-front area still returns to depot.
    assert order_travel([0], assignment, slots) == pytest.approx(33.0 + 4.0)
    assert order_travel([], assignment, slots) == 0.0


def test_policies_feasible_and_complete(data):
    slots, skus, train, _ = data
    rng = np.random.default_rng(42)
    for assignment in (random_assignment(rng, skus, slots),
                       abc_assignment(skus, slots)):
        assert feasible(skus, slots, assignment)
        assert len(set(assignment.tolist())) == 240


def test_annealing_delta_matches_full_objective(data):
    slots, skus, train, _ = data
    affinity = affinity_matrix(train, len(skus))
    start = abc_assignment(skus, slots)
    best, info = simulated_annealing(
        start, skus, slots, affinity, affinity_weight=0.025,
        iterations=4000, seed=42
    )
    recomputed = proxy_objective(best, skus, slots, affinity, 0.025)
    assert recomputed == pytest.approx(info["proxy_best"], abs=1e-6)
    assert feasible(skus, slots, best)


def test_optimised_beats_abc_on_held_out_orders(data):
    slots, skus, train, test = data
    affinity = affinity_matrix(train, len(skus))
    abc = abc_assignment(skus, slots)
    best, _ = simulated_annealing(
        abc, skus, slots, affinity, affinity_weight=0.025,
        iterations=150000, seed=42
    )
    assert (evaluate(best, test, slots)["mean_travel_m"]
            < evaluate(abc, test, slots)["mean_travel_m"])


def test_reproducible(data):
    slots, skus, train, test = data
    slots2, skus2, train2, test2 = generate(42)
    assert train == train2 and test == test2
    assert skus["pick_probability"].equals(skus2["pick_probability"])
