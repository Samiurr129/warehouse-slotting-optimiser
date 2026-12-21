"""Run the full slotting pipeline and write outputs and figures.

Usage: python main.py
Seed 42 throughout, so every number is reproducible.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import charts
from src.data import SEED, generate
from src.slotting import (
    abc_assignment,
    affinity_matrix,
    aisle_pick_shares,
    evaluate,
    feasible,
    proxy_objective,
    random_assignment,
    simulated_annealing,
)

ROOT = Path(__file__).resolve().parent
AFFINITY_WEIGHTS = [0.01, 0.02, 0.025, 0.03]
ITERATIONS = 150000


def run_pipeline(iterations: int = ITERATIONS):
    slots, skus, train_orders, test_orders = generate(SEED)
    affinity = affinity_matrix(train_orders, len(skus))

    rng = np.random.default_rng(SEED)
    policies = {
        "Random": random_assignment(rng, skus, slots),
        "ABC velocity": abc_assignment(skus, slots),
    }
    # Select the affinity weight by travel on the training orders
    # only. Held-out test orders are touched once, for reporting.
    sweep = []
    best_run = None
    for weight in AFFINITY_WEIGHTS:
        candidate, cand_info = simulated_annealing(
            policies["ABC velocity"], skus, slots, affinity,
            affinity_weight=weight, iterations=iterations, seed=SEED,
        )
        train_travel = evaluate(
            candidate, train_orders, slots)["mean_travel_m"]
        sweep.append({"affinity_weight": weight,
                      "train_mean_travel_m": float(train_travel)})
        if best_run is None or train_travel < best_run[0]:
            best_run = (train_travel, weight, candidate, cand_info)
    _, chosen_weight, optimised, info = best_run
    info = {**info, "chosen_affinity_weight": chosen_weight,
            "weight_sweep_train": sweep}
    policies["Optimised (annealing)"] = optimised

    results = {}
    for name, assignment in policies.items():
        assert feasible(skus, slots, assignment), name
        assert len(set(assignment.tolist())) == len(skus), name
        res = evaluate(assignment, test_orders, slots)
        res["proxy_objective"] = proxy_objective(
            assignment, skus, slots, affinity,
            info["chosen_affinity_weight"]
        )
        res["aisle_shares"] = aisle_pick_shares(
            assignment, test_orders, slots
        )
        results[name] = res
    return slots, skus, train_orders, test_orders, affinity, policies, results, info


def main() -> None:
    (slots, skus, train_orders, test_orders, affinity,
     policies, results, info) = run_pipeline()

    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)

    summary = {}
    for name, res in results.items():
        summary[name] = {
            k: (float(v) if isinstance(v, (int, float, np.floating))
                else v)
            for k, v in res.items()
            if k not in ("travels", "aisle_shares")
        }
        summary[name]["max_aisle_pick_share"] = float(
            res["aisle_shares"].max()
        )
    base = results["ABC velocity"]["mean_travel_m"]
    rand = results["Random"]["mean_travel_m"]
    opt = results["Optimised (annealing)"]["mean_travel_m"]
    summary["headline"] = {
        "optimised_vs_abc_pct": float((base - opt) / base * 100),
        "optimised_vs_random_pct": float((rand - opt) / rand * 100),
        "abc_vs_random_pct": float((rand - base) / rand * 100),
        "annealing": {k: v for k, v in info.items() if k != "history"},
        "n_skus": int(len(skus)),
        "n_slots": int(len(slots)),
        "n_train_orders": len(train_orders),
        "n_test_orders": len(test_orders),
        "mean_lines_test": float(results["Random"]["mean_lines"]),
        "heavy_skus": int(skus["heavy"].sum()),
        "seed": SEED,
    }
    (ROOT / "outputs" / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    rows = []
    for name, assignment in policies.items():
        frame = skus[["sku_code", "family", "weight_kg", "heavy",
                      "pick_probability"]].copy()
        slot_rows = slots.iloc[assignment].reset_index(drop=True)
        frame["policy"] = name
        frame["aisle"] = slot_rows["aisle"].to_numpy()
        frame["bay"] = slot_rows["bay"].to_numpy()
        frame["level"] = slot_rows["level"].to_numpy()
        rows.append(frame)
    pd.concat(rows).to_csv(
        ROOT / "outputs" / "assignments.csv", index=False
    )
    pd.DataFrame(
        {"iteration": np.arange(len(info["history"])) * info["history_step"],
         "best_proxy": info["history"]}
    ).to_csv(ROOT / "outputs" / "convergence.csv", index=False)
    pd.DataFrame(
        {name: res["aisle_shares"] for name, res in results.items()}
    ).rename_axis("aisle").to_csv(
        ROOT / "outputs" / "aisle_pick_shares.csv"
    )

    charts.travel_comparison(
        results, ROOT / "figures" / "01_travel_comparison.png")
    charts.travel_distribution(
        results, ROOT / "figures" / "02_travel_distribution.png")
    charts.layout_heatmap(
        policies["ABC velocity"], skus, slots,
        "ABC velocity layout: pick share by slot",
        ROOT / "figures" / "03_layout_abc.png")
    charts.layout_heatmap(
        policies["Optimised (annealing)"], skus, slots,
        "Optimised layout: pick share by slot",
        ROOT / "figures" / "04_layout_optimised.png")
    charts.convergence(
        info["history"], ROOT / "figures" / "05_convergence.png")
    charts.aisle_congestion(
        {n: r["aisle_shares"] for n, r in results.items()},
        ROOT / "figures" / "06_aisle_congestion.png")
    charts.family_affinity(
        skus, affinity, ROOT / "figures" / "07_family_affinity.png")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
