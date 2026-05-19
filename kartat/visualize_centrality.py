#!/usr/bin/env python3
"""
visualize_centrality.py — bar charts of top cities per centrality measure.

Usage:
    python visualize_centrality.py                    # reads results.csv in same folder
    python visualize_centrality.py --csv results.csv
    python visualize_centrality.py --top 15
"""

import argparse
import csv
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

BASE = Path(__file__).parent

# Roman-inspired color palette
MEASURE_COLORS = {
    "degree":      "#b5421a",   # terracotta
    "betweenness": "#1a3a5c",   # deep blue
    "closeness":   "#4a7c3f",   # roman green
    "eigenvector": "#8b6914",   # gold
}

MEASURE_LABELS = {
    "degree":      "Degree Centrality\n(major junctions)",
    "betweenness": "Betweenness Centrality\n(shortest paths / 'all roads lead to Rome?')",
    "closeness":   "Closeness Centrality\n(avg. distance to all other nodes)",
    "eigenvector": "Eigenvector Centrality\n(connected to important nodes)",
}

HIGHLIGHT_CITY = "Roma"


def load_csv(path: Path) -> dict:
    """Return {measure: [(label, score), ...]} — only rows with a real city name."""
    data = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            city = row["city"].strip()
            if not city:
                continue  # skip unnamed nodes
            data[row["measure"]].append((city, float(row["score"]), row["rank"]))
    return data


def plot_measure(ax, rows, measure, top_n, color):
    """Draw a horizontal bar chart for one measure on the given axes."""
    # Take top_n, reverse so highest is at top
    subset = rows[:top_n][::-1]
    labels = [r[0] for r in subset]
    scores = [r[1] for r in subset]

    bar_colors = [
        "#c9a84c" if HIGHLIGHT_CITY.lower() in lbl.lower() else color
        for lbl in labels
    ]

    bars = ax.barh(labels, scores, color=bar_colors, edgecolor="white", linewidth=0.4)

    # Value labels
    for bar, score in zip(bars, scores):
        ax.text(bar.get_width() + max(scores) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{score:.4f}", va="center", ha="left", fontsize=7, color="#444")

    ax.set_title(MEASURE_LABELS.get(measure, measure), fontsize=9, pad=6, loc="left")
    ax.set_xlabel("Centrality score", fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.tick_params(axis="x", labelsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0, max(scores) * 1.15)


def make_figure(data, top_n, output_path):
    measures = ["degree", "betweenness", "closeness", "eigenvector"]
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), facecolor="#faf8f4")
    fig.patch.set_facecolor("#faf8f4")

    for ax, measure in zip(axes.flat, measures):
        ax.set_facecolor("#faf8f4")
        rows = data.get(measure, [])
        if not rows:
            ax.text(0.5, 0.5, f"No data for {measure}", ha="center", va="center")
            continue
        plot_measure(ax, rows, measure, top_n, MEASURE_COLORS[measure])

    # Legend for Roma highlight
    roma_patch  = mpatches.Patch(color="#c9a84c", label="Roma")
    other_patch = mpatches.Patch(color="#888", label="Other city / unnamed node")
    fig.legend(handles=[roma_patch, other_patch],
               loc="lower center", ncol=2, fontsize=9,
               framealpha=0.7, bbox_to_anchor=(0.5, 0.01))

    fig.suptitle("Roman Road Network — Centrality Analysis", fontsize=14,
                 fontweight="bold", y=0.98, color="#1a1a2e")
    fig.text(0.5, 0.955,
             "Top nodes per measure. Gold bar = Roma. Unnamed nodes shown as coordinates.",
             ha="center", fontsize=8, color="#666")

    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    plt.savefig(output_path, format="jpeg", dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Figure saved → {output_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--csv",  type=str, default="results.csv", help="Input CSV from analyze_centrality.py")
    parser.add_argument("--top",  type=int, default=10,            help="Top N nodes to show per measure")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = BASE / csv_path
    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found. Run analyze_centrality.py --csv results.csv first.")
        return

    print(f"Loading {csv_path} …", flush=True)
    data = load_csv(csv_path)

    output_path = BASE / "centrality_barcharts.jpg"
    make_figure(data, args.top, output_path)


if __name__ == "__main__":
    main()