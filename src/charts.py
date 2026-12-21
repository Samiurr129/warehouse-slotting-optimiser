"""Matplotlib figures for the README and outputs."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLOURS = {"Random": "#9aa5b1", "ABC velocity": "#2e6fbb",
           "Optimised (annealing)": "#0f8b6c"}


def travel_comparison(results: dict, path) -> None:
    names = list(results)
    means = [results[n]["mean_travel_m"] for n in names]
    p90 = [results[n]["p90_travel_m"] for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.arange(len(names))
    ax.bar(x - 0.2, means, width=0.4, label="Mean travel",
           color=[COLOURS[n] for n in names])
    ax.bar(x + 0.2, p90, width=0.4, label="90th percentile",
           color=[COLOURS[n] for n in names], alpha=0.45)
    for xi, v in zip(x - 0.2, means):
        ax.text(xi, v + 1.5, f"{v:.1f} m", ha="center", fontsize=10)
    ax.set_xticks(x, names)
    ax.set_ylabel("Picker travel per order (metres)")
    ax.set_title("Held-out order travel by slotting policy")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def travel_distribution(results: dict, path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for name, res in results.items():
        ax.hist(res["travels"], bins=40, alpha=0.55, label=name,
                color=COLOURS[name], density=True)
    ax.set_xlabel("Travel per order (metres)")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of travel per held-out order")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def layout_heatmap(assignment, skus, slots, title, path) -> None:
    """Pick frequency by slot position: aisle across, bay up."""
    grid = np.zeros((slots["bay"].nunique(), slots["aisle"].nunique()))
    slot_rows = slots.iloc[assignment]
    for (_, row), p in zip(slot_rows.iterrows(),
                           skus["pick_probability"]):
        grid[int(row["bay"]), int(row["aisle"])] += p
    fig, ax = plt.subplots(figsize=(8, 4.8))
    im = ax.imshow(grid, origin="lower", aspect="auto",
                   cmap="YlOrRd")
    ax.set_xlabel("Aisle (depot at front centre, below the plot)")
    ax.set_ylabel("Bay (0 = nearest the front cross-aisle)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Share of all picks in slot")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def convergence(history, path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(np.arange(len(history)) * 500, history, color="#0f8b6c")
    ax.set_xlabel("Annealing iterations")
    ax.set_ylabel("Best proxy objective found")
    ax.set_title("Simulated annealing convergence")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def aisle_congestion(shares: dict, path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.6))
    aisles = np.arange(1, 13)
    for name, s in shares.items():
        ax.plot(aisles, s * 100, marker="o", label=name,
                color=COLOURS[name])
    ax.set_xlabel("Aisle")
    ax.set_ylabel("Share of picks (%)")
    ax.set_title("Pick concentration by aisle (congestion proxy)")
    ax.set_xticks(aisles)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def family_affinity(skus, affinity, path) -> None:
    """Mean co-pick rate between product families."""
    fams = skus["family"].unique()
    mat = np.zeros((len(fams), len(fams)))
    for a in range(len(fams)):
        for b in range(len(fams)):
            ia = skus.index[skus["family_idx"] == a].to_numpy()
            ib = skus.index[skus["family_idx"] == b].to_numpy()
            mat[a, b] = affinity[np.ix_(ia, ib)].mean()
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(len(fams)), fams, rotation=45, ha="left")
    ax.set_yticks(range(len(fams)), fams)
    ax.set_title("Mean co-pick rate between families (train orders)")
    fig.colorbar(im, ax=ax, label="Co-pick rate per SKU pair")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
