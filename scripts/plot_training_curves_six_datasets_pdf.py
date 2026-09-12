from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "pdf" / "figure_training_curves_six_datasets.pdf"

DATASETS = [
    {
        "label": "DBLP",
        "compare": ROOT / "results" / "formal_dblp_compare_runs10_epochs401_pat20_seed2_h64_b16384.json",
        "compare_key": "DBLP",
        "plus": ROOT / "results" / "formal_dblp_aslam_plus_runs10_epochs401_pat20_seed2_h64_b16384.json",
        "plus_key": "DBLP",
    },
    {
        "label": "PubMed",
        "compare": ROOT / "results" / "formal_pubmed_compare_runs10_epochs401_pat20_seed2_h64_b16384.json",
        "compare_key": "PubMed",
        "plus": ROOT / "results" / "formal_pubmed_aslam_plus_runs10_epochs401_pat20_seed2_h64_b16384.json",
        "plus_key": "PubMed",
    },
    {
        "label": "Amazon Photo",
        "compare": ROOT / "results" / "revision_2026" / "formal_amazon_photo_compare_runs10_epochs401_pat20_seed2_h64_b16384.json",
        "compare_key": "Amazon_Photo",
        "plus": None,
        "plus_key": None,
    },
    {
        "label": "Coauthor CS",
        "compare": ROOT / "results" / "revision_2026" / "canonical_results" / "formal_coauthor_cs_compare_runs10_epochs401_pat20_seed2_h64_b16384.json",
        "compare_key": "coauthor_cs",
        "plus": ROOT / "results" / "revision_2026" / "canonical_results" / "formal_coauthor_cs_aslam_plus_runs10_epochs401_pat20_seed2_h64_b16384.json",
        "plus_key": "coauthor_cs",
    },
    {
        "label": "CoRA",
        "compare": ROOT / "results" / "formal_cora_compare_runs10_epochs401_pat20_seed2_h64_b4096.json",
        "compare_key": "CoRA",
        "plus": ROOT / "results" / "formal_cora_aslam_plus_runs10_epochs401_pat20_seed2_h64_b4096.json",
        "plus_key": "CoRA",
    },
    {
        "label": "Twitch-EN",
        "compare": ROOT / "results" / "formal_twitch_en_compare_runs10_epochs401_pat20_seed2_h64_b8192.json",
        "compare_key": "Twitch_EN",
        "plus": ROOT / "results" / "formal_twitch_en_aslam_plus_runs10_epochs401_pat20_seed2_h64_b8192.json",
        "plus_key": "Twitch_EN",
    },
]

SERIES = {
    "aslam": {"label": "ASLAM", "color": "#4C72B0", "linestyle": "-", "marker": "o"},
    "aslam_ssmattn": {"label": "EPIC-Fuse", "color": "#55A868", "linestyle": "-", "marker": "D"},
}
SERIES_ORDER = ("aslam", "aslam_ssmattn")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_model_runs(dataset: dict, model_key: str) -> list[dict]:
    if model_key == "aslam_plus":
        if dataset["plus"] is None:
            return []
        payload = load_json(dataset["plus"])
        block = payload["datasets"][dataset["plus_key"]]["aslam_plus"]
    else:
        payload = load_json(dataset["compare"])
        block = payload["datasets"][dataset["compare_key"]][model_key]
    return block["runs"]


def aggregate(runs: list[dict], metric: str) -> dict[str, np.ndarray]:
    histories: list[dict[int, float]] = []
    last_epoch = 0
    for run in runs:
        values: dict[int, float] = {}
        for entry in run.get("history", []):
            epoch = int(entry["epoch"])
            if metric == "loss":
                value = float(entry["loss"])
            elif metric == "val_auc":
                value = float(entry["val"]["AUC"]) * 100.0
            elif metric == "val_ap":
                value = float(entry["val"]["AP"]) * 100.0
            else:
                raise ValueError(metric)
            values[epoch] = value
            last_epoch = max(last_epoch, epoch)
        histories.append(values)

    epochs: list[int] = []
    means: list[float] = []
    for epoch in range(1, last_epoch + 1):
        values = [history[epoch] for history in histories if epoch in history]
        if values:
            epochs.append(epoch)
            means.append(float(np.mean(values)))
    return {"epoch": np.asarray(epochs), "mean": np.asarray(means)}


def y_limits(blocks: list[dict[str, np.ndarray]], percentage: bool) -> tuple[float, float]:
    values = [block["mean"] for block in blocks if block["mean"].size]
    if not values:
        return (0.0, 1.0)
    lower = min(float(np.min(value)) for value in values)
    upper = max(float(np.max(value)) for value in values)
    if percentage:
        return max(0.0, np.floor((lower - 0.5) / 2.0) * 2.0), min(100.0, np.ceil((upper + 0.5) / 2.0) * 2.0)
    return 0.0, upper * 1.08 if upper > 0 else 1.0


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )
    metric_rows = [
        ("val_auc", "(a)\nValidation AUC (%)", True),
        ("val_ap", "(b)\nValidation AP (%)", True),
        ("loss", "(c)\nTraining Loss", False),
    ]
    trend = {
        dataset["label"]: {
            model_key: {metric: aggregate(load_model_runs(dataset, model_key), metric) for metric, _, _ in metric_rows}
            for model_key in SERIES_ORDER
        }
        for dataset in DATASETS
    }

    fig, axes = plt.subplots(3, 6, figsize=(7.15, 4.65), dpi=300, squeeze=False)
    for row_idx, (metric, row_label, percentage) in enumerate(metric_rows):
        for col_idx, dataset in enumerate(DATASETS):
            ax = axes[row_idx, col_idx]
            blocks = [trend[dataset["label"]][model_key][metric] for model_key in SERIES_ORDER]
            lower, upper = y_limits(blocks, percentage)
            for model_key in SERIES_ORDER:
                block = trend[dataset["label"]][model_key][metric]
                if not block["epoch"].size:
                    continue
                meta = SERIES[model_key]
                markevery = max(1, len(block["epoch"]) // 9)
                ax.plot(
                    block["epoch"],
                    block["mean"],
                    color=meta["color"],
                    linestyle=meta["linestyle"],
                    linewidth=0.95,
                    marker=meta["marker"],
                    markersize=2.0,
                    markevery=markevery,
                    label=meta["label"],
                )
            ax.set_ylim(lower, upper)
            ax.grid(axis="y", linestyle=(0, (2, 2)), linewidth=0.38, color="#BFC5CC", alpha=0.9)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_linewidth(0.55)
            ax.spines["bottom"].set_linewidth(0.55)
            ax.tick_params(axis="both", which="major", length=2.3, width=0.45, labelsize=4.5, pad=1.0)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            if row_idx == 0:
                ax.set_title(dataset["label"], fontsize=7.2, pad=2.5)
            if col_idx == 0:
                ax.set_ylabel(row_label, fontsize=5.8, labelpad=2.5)
            else:
                ax.set_ylabel("")
            if row_idx == len(metric_rows) - 1:
                ax.set_xlabel("Epoch", fontsize=5.8, labelpad=2.0)
            else:
                ax.set_xlabel("")

    handles = [
        plt.Line2D([], [], color=SERIES[key]["color"], linestyle=SERIES[key]["linestyle"], marker=SERIES[key]["marker"], linewidth=0.95, markersize=2.8, label=SERIES[key]["label"])
        for key in SERIES_ORDER
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.992), ncol=3, frameon=False, fontsize=6.5, handlelength=1.8, columnspacing=1.6, handletextpad=0.35)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.90, bottom=0.105, wspace=0.30, hspace=0.50)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
