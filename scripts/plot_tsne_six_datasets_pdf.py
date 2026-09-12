from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[1]
OLD_SUMMARY = ROOT / "results" / "tsne" / "tsne_visualization_summary.json"
PHOTO_SUMMARY = ROOT / "results" / "tsne_real" / "tsne_visualization_summary.json"
OUTPUT = ROOT / "output" / "pdf" / "figure_tsne_six_datasets.pdf"


def load_summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def dataset_bundle(name: str, summary: dict, key: str | None = None) -> dict:
    item = summary["datasets"][key or name]
    coords_path = ROOT / item["coords_path"]
    payload = np.load(coords_path)
    return {
        "name": name,
        "coords": payload["coords"],
        "labels": payload["labels"].astype(int),
        "auc": item["best_test"]["AUC"],
        "ap": item["best_test"]["AP"],
    }


def plot_dataset(ax: plt.Axes, item: dict, blue: str, orange: str) -> None:
    coords = item["coords"]
    labels = item["labels"]
    negative = labels == 0
    positive = labels == 1
    ax.scatter(
        coords[negative, 0],
        coords[negative, 1],
        s=3.0,
        color=blue,
        alpha=0.78,
        linewidths=0,
        rasterized=True,
    )
    ax.scatter(
        coords[positive, 0],
        coords[positive, 1],
        s=3.0,
        color=orange,
        alpha=0.78,
        linewidths=0,
        rasterized=True,
    )
    x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
    y_min, y_max = coords[:, 1].min(), coords[:, 1].max()
    x_pad = max((x_max - x_min) * 0.06, 1.0)
    y_pad = max((y_max - y_min) * 0.06, 1.0)
    x_low, x_high = x_min - x_pad, x_max + x_pad
    y_low, y_high = y_min - y_pad, y_max + y_pad
    ax.set_xlim(x_low, x_high)
    ax.set_ylim(y_low, y_high)
    ax.set_box_aspect(1)
    ax.set_title(item["name"], fontsize=8.3, pad=3.0)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.tick_params(axis="both", labelsize=5.1, width=0.35, length=2.0, pad=1.2)
    ax.ticklabel_format(style="plain", axis="both", useOffset=False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle=":", linewidth=0.35, color="#bfc5cc", alpha=0.9)
    for spine in ax.spines.values():
        spine.set_color("#777777")
        spine.set_linewidth(0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
def main() -> None:
    old_summary = load_summary(OLD_SUMMARY)
    photo_summary = load_summary(PHOTO_SUMMARY)
    items = [
        dataset_bundle("DBLP", old_summary),
        dataset_bundle("PubMed", old_summary),
        dataset_bundle("Amazon Photo", photo_summary, key="amazon_photo"),
        dataset_bundle("Coauthor CS", old_summary, key="amz_Photo"),
        dataset_bundle("CoRA", old_summary),
        dataset_bundle("Twitch-EN", old_summary, key="Twitch_EN"),
    ]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    blue = "#5b83b8"
    orange = "#e49a5b"
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.65), dpi=300)
    axes = axes.ravel()
    for ax, item in zip(axes, items):
        plot_dataset(ax, item, blue, orange)

    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=4.2, color=blue, label="Negative edge"),
        Line2D([], [], marker="o", linestyle="", markersize=4.2, color=orange, label="Positive edge"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.992),
        ncol=2,
        frameon=False,
        fontsize=7.2,
        handletextpad=0.45,
        columnspacing=1.4,
    )
    fig.subplots_adjust(left=0.045, right=0.985, top=0.90, bottom=0.055, wspace=0.17, hspace=0.30)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, format="pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUTPUT.with_suffix(".png"), format="png", dpi=360, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
