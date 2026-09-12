from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from plot_ablation_bars import configure_publication_style, save_figure


PALETTE = {
    "input": "#F4F5F7",
    "attr": "#D7E4F4",
    "struct": "#DDECE4",
    "pair": "#F5E8CC",
    "enhanced": "#E3EFD8",
    "final": "#F2D8D1",
    "note": "#FAFAFA",
    "edge": "#2F3338",
    "panel": "#FCFCFD",
    "panel_edge": "#AAB2BD",
    "title": "#20242A",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw a journal-style architecture diagram for ASLAM-SSAF."
    )
    parser.add_argument("--output_dir", type=Path, default=Path("Figure"))
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument(
        "--variant",
        choices=("all", "journal", "aslam", "ssaf-detail"),
        default="all",
        help="Which architecture style to render.",
    )
    parser.add_argument(
        "--hide_header_text",
        action="store_true",
        help="Render a version without the top title and subtitle text.",
    )
    return parser.parse_args()


def add_box(ax, x: float, y: float, w: float, h: float, text: str, facecolor: str, fontsize: float = 10.2) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=1.2",
        linewidth=1.15,
        edgecolor=PALETTE["edge"],
        facecolor=facecolor,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center", fontsize=fontsize, zorder=4)


def add_panel(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    fontsize: float = 10.0,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=1.6",
        linewidth=1.0,
        linestyle=(0, (4, 2)),
        edgecolor=PALETTE["panel_edge"],
        facecolor=PALETTE["panel"],
        zorder=0,
    )
    ax.add_patch(patch)
    ax.text(
        x + 1.6,
        y + h - 3.0,
        title,
        ha="left",
        va="top",
        fontsize=fontsize,
        weight="semibold",
        color=PALETTE["title"],
        zorder=1,
    )


def add_note(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fontsize: float = 8.6,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=1.0",
        linewidth=0.9,
        linestyle=(0, (3, 2)),
        edgecolor="#8A8F98",
        facecolor=PALETTE["note"],
        zorder=1,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center", fontsize=fontsize, zorder=2)


def add_arrow(ax, x1: float, y1: float, x2: float, y2: float, connection: str | None = None) -> None:
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=12.5,
        linewidth=1.25,
        color=PALETTE["edge"],
        shrinkA=0.0,
        shrinkB=0.0,
        connectionstyle=connection or "arc3,rad=0.0",
        zorder=2,
    )
    ax.add_patch(arrow)


def add_poly_arrow(ax, points: list[tuple[float, float]]) -> None:
    if len(points) < 2:
        return
    xs, ys = zip(*points)
    ax.plot(
        xs,
        ys,
        color=PALETTE["edge"],
        linewidth=1.25,
        solid_capstyle="butt",
        solid_joinstyle="miter",
        zorder=2,
    )
    x1, y1 = points[-2]
    x2, y2 = points[-1]
    head_len = 2.2
    if abs(x2 - x1) >= abs(y2 - y1):
        head_x = x2 - head_len if x2 >= x1 else x2 + head_len
        add_arrow(ax, head_x, y2, x2, y2)
    else:
        head_y = y2 - head_len if y2 >= y1 else y2 + head_len
        add_arrow(ax, x2, head_y, x2, y2)


def add_label(
    ax,
    x: float,
    y: float,
    text: str,
    fontsize: float = 8.8,
    ha: str = "left",
) -> None:
    ax.text(
        x,
        y,
        text,
        fontsize=fontsize,
        color="#5E6977",
        style="italic",
        ha=ha,
        va="center",
        zorder=5,
    )


def save_outputs(fig, output_dir: Path, dpi: int, stem: str, include_default_alias: bool = False) -> None:
    outputs = [
        output_dir / f"{stem}.png",
        output_dir / f"{stem}.pdf",
        output_dir / f"figure_{stem}.tif",
        output_dir / f"figure_{stem}.pdf",
    ]
    if include_default_alias:
        outputs.extend(
            [
                output_dir / "model_architecture_aslam_ssaf.png",
                output_dir / "model_architecture_aslam_ssaf.pdf",
                output_dir / "figure_model_architecture_aslam_ssaf.tif",
                output_dir / "figure_model_architecture_aslam_ssaf.pdf",
            ]
        )
    for output_path in outputs:
        save_figure(fig, output_path, dpi)


def draw_journal_architecture(output_dir: Path, dpi: int, hide_header_text: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(15.5, 8.4), dpi=240)
    ax.set_xlim(0, 156)
    ax.set_ylim(0, 88)
    ax.axis("off")

    add_panel(ax, 2, 12, 15, 60, "Inputs")
    add_panel(ax, 20, 52, 100, 18, "Dual-Branch Representation Learning")
    add_panel(ax, 20, 32, 100, 18, "Structure-Aware Sequential Encoding")
    add_panel(ax, 20, 12, 100, 18, "Edge-Level Pair Modeling")
    add_panel(ax, 125, 12, 25, 60, "Adaptive Fusion and Prediction", fontsize=9.2)

    add_box(ax, 4.9, 56.0, 10.4, 8.0, "Node Attributes\n$X$", PALETTE["input"])
    add_box(ax, 4.9, 36.0, 10.4, 8.0, "Graph Topology\n$A$", PALETTE["input"])
    add_box(ax, 4.9, 14.2, 10.4, 8.0, "Edge Heuristics\n$e_{uv}$", PALETTE["input"])

    add_box(ax, 23.0, 55.6, 16.5, 8.8, "Attribute Encoder\nMLP", PALETTE["attr"])
    add_box(ax, 43.0, 55.6, 18.5, 8.8, "Attribute Node\nEmbeddings $h^A$", PALETTE["attr"], fontsize=9.6)
    add_box(ax, 66.0, 55.6, 18.0, 8.8, "Attribute / Structure\nPair Scorers", PALETTE["pair"], fontsize=9.45)
    add_box(ax, 88.8, 55.6, 16.0, 8.8, "Base Fusion\nGate", PALETTE["pair"], fontsize=9.8)
    add_box(ax, 108.6, 55.6, 10.8, 8.8, "Base Score\n$\\ell_{base}$", PALETTE["pair"], fontsize=9.0)

    add_box(ax, 23.0, 34.6, 15.5, 8.8, "Residual GCN\nEncoder", PALETTE["struct"], fontsize=9.6)
    add_box(ax, 42.0, 34.6, 19.0, 8.8, "Local-Global Graph\nEncoder\nGATv2 + GCN", PALETTE["struct"], fontsize=8.3)
    add_box(ax, 65.0, 34.6, 20.0, 8.8, "Bidirectional SGSM\nDepthwise Conv +\nGated Recurrence", PALETTE["struct"], fontsize=7.8)
    add_box(ax, 89.0, 34.6, 14.8, 8.8, "Structure Node\nEmbeddings $h^S$", PALETTE["struct"], fontsize=9.1)
    add_note(ax, 106.2, 35.0, 11.2, 6.8, "Multi-scale states\n$\\{h^{(0)},\\ldots,h^{(L)}\\}$")

    add_box(ax, 37.5, 12.8, 21.0, 9.2, "Pair Composer\n$[u,v,|u-v|,u\\odot v,e_{uv}]$", PALETTE["pair"], fontsize=9.65)
    add_box(ax, 63.0, 12.8, 15.4, 9.2, "Pairwise Token\nAttention", PALETTE["enhanced"], fontsize=9.7)
    add_box(ax, 82.5, 12.8, 16.4, 9.2, "SGSM-Attention\nPair Fusion", PALETTE["enhanced"], fontsize=9.25)
    add_box(ax, 103.0, 12.8, 15.2, 9.2, "Expert Mix\n$\\ell_{expert}$", PALETTE["enhanced"], fontsize=9.65)
    add_note(ax, 64.0, 22.0, 38.5, 3.1, "Pair tokens: $[h_u^A,h_v^A,h_u^S,h_v^S,\\phi_A,\\phi_S,\\phi_\\Delta,\\phi_\\mu,\\phi_e]$")

    add_note(ax, 127.0, 58.4, 20.8, 4.1, "$\\ell_{uv}=(1-\\alpha_{uv})\\ell_{base}+\\alpha_{uv}\\ell_{expert}$", fontsize=8.1)
    add_box(ax, 129.2, 41.0, 18.0, 9.2, "Adaptive Edge Gate\n$\\alpha_{uv}$", PALETTE["final"], fontsize=9.8)
    add_box(ax, 129.2, 22.0, 18.0, 10.0, "Final Link Logit\n$\\ell_{uv}$", PALETTE["final"], fontsize=9.65)

    add_arrow(ax, 15.3, 60.0, 23.0, 60.0)
    add_arrow(ax, 39.5, 60.0, 43.0, 60.0)
    add_arrow(ax, 61.5, 60.0, 66.0, 60.0)
    add_arrow(ax, 84.0, 60.0, 88.8, 60.0)
    add_arrow(ax, 104.8, 60.0, 108.6, 60.0)

    add_arrow(ax, 15.3, 40.0, 23.0, 40.0)
    add_arrow(ax, 38.5, 39.0, 42.0, 39.0)
    add_arrow(ax, 61.0, 39.0, 65.0, 39.0)
    add_arrow(ax, 85.0, 39.0, 89.0, 39.0)

    add_arrow(ax, 15.3, 17.4, 37.5, 17.4)
    add_arrow(ax, 58.5, 17.4, 63.0, 17.4)
    add_arrow(ax, 78.4, 17.4, 82.5, 17.4)
    add_arrow(ax, 98.9, 17.4, 103.0, 17.4)

    add_poly_arrow(ax, [(50.2, 55.6), (50.2, 27.0), (43.6, 27.0), (43.6, 22.0)])
    add_poly_arrow(ax, [(96.4, 34.6), (96.4, 27.0), (54.8, 27.0), (54.8, 22.0)])

    add_poly_arrow(ax, [(119.4, 60.0), (123.2, 60.0), (123.2, 47.8), (129.2, 47.8)])
    add_poly_arrow(ax, [(103.8, 39.0), (103.8, 44.8), (129.2, 44.8)])
    add_poly_arrow(ax, [(118.2, 17.4), (124.2, 17.4), (124.2, 42.0), (129.2, 42.0)])
    add_arrow(ax, 138.2, 41.0, 138.2, 32.0)

    if not hide_header_text:
        ax.text(2.5, 81.0, "ASLAM-SSAF Architecture", fontsize=15.6, weight="semibold")
        ax.text(
            2.5,
            76.8,
            "Selective State and Attention Fusion for Attribute-Structure Link Prediction",
            fontsize=11.0,
        )
    save_outputs(
        fig,
        output_dir,
        dpi,
        stem=(
            "model_architecture_aslam_ssaf_journalstyle_notext"
            if hide_header_text
            else "model_architecture_aslam_ssaf_journalstyle"
        ),
        include_default_alias=False,
    )
    plt.close(fig)


def draw_aslam_architecture(output_dir: Path, dpi: int, hide_header_text: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(15.2, 8.0), dpi=240)
    ax.set_xlim(0, 152)
    ax.set_ylim(0, 84)
    ax.axis("off")

    add_panel(ax, 2, 10, 16.5, 60, "Inputs")
    add_panel(ax, 20, 50, 100, 20, "Attribute Branch")
    add_panel(ax, 20, 30, 100, 18, "Edge Interaction and Fusion")
    add_panel(ax, 20, 10, 100, 18, "Structure Branch")
    add_panel(ax, 125, 10, 23, 60, "Output Head")

    add_box(ax, 4.1, 55.4, 11.2, 8.0, "Node Attributes\n$X$", PALETTE["input"], fontsize=9.55)
    add_box(ax, 4.1, 32.8, 11.2, 8.0, "Edge Heuristics\n$e_{uv}$", PALETTE["input"], fontsize=9.55)
    add_box(ax, 4.1, 12.6, 11.2, 8.0, "Graph Topology\n$A$", PALETTE["input"], fontsize=9.55)

    add_box(ax, 23.0, 55.0, 16.5, 8.8, "Attribute Encoder\nMLP", PALETTE["attr"], fontsize=10.0)
    add_box(ax, 43.0, 55.0, 18.0, 8.8, "Attribute Embeddings\n$h^A$", PALETTE["attr"], fontsize=10.0)
    add_box(ax, 65.5, 55.0, 17.5, 8.8, "Attribute / Structure\nPair Scorers", PALETTE["pair"], fontsize=9.65)
    add_box(ax, 87.5, 55.0, 15.8, 8.8, "Base Fusion\nGate", PALETTE["pair"], fontsize=9.8)
    add_box(ax, 107.0, 55.0, 10.8, 8.8, "Base Score\n$\\ell_{base}$", PALETTE["pair"], fontsize=9.0)

    add_box(ax, 41.8, 32.2, 20.5, 9.2, "Pair Composer\n$[u,v,|u-v|,u\\odot v,e_{uv}]$", PALETTE["pair"], fontsize=9.7)
    add_box(ax, 66.5, 32.2, 15.2, 9.2, "Pairwise Token\nAttention", PALETTE["enhanced"], fontsize=9.8)
    add_box(ax, 85.5, 32.2, 16.2, 9.2, "SGSM-Attention\nPair Fusion", PALETTE["enhanced"], fontsize=9.35)
    add_box(ax, 103.5, 32.2, 15.0, 9.2, "Expert Mix\n$\\ell_{expert}$", PALETTE["enhanced"], fontsize=9.7)
    add_note(ax, 69.0, 42.4, 31.8, 2.5, "Pair tokens: $[h_u^A,h_v^A,h_u^S,h_v^S,\\phi_A,\\phi_S,\\phi_\\Delta,\\phi_\\mu,\\phi_e]$", fontsize=8.0)

    add_box(ax, 23.0, 12.2, 15.0, 8.8, "Residual GCN\nEncoder", PALETTE["struct"], fontsize=9.9)
    add_box(ax, 44.5, 12.2, 18.8, 8.8, "Local-Global Graph\nEncoder\nGATv2 + GCN", PALETTE["struct"], fontsize=8.3)
    add_box(ax, 67.0, 12.2, 20.0, 8.8, "Bidirectional SGSM\nDepthwise Conv +\nGated Recurrence", PALETTE["struct"], fontsize=7.8)
    add_box(ax, 90.5, 12.2, 15.5, 8.8, "Structure Embeddings\n$h^S$", PALETTE["struct"], fontsize=9.0)
    add_note(ax, 108.2, 21.0, 10.2, 4.6, "Multi-scale states\n$\\{h^{(0)},\\ldots,h^{(L)}\\}$", fontsize=8.0)

    add_note(ax, 126.8, 60.4, 19.2, 3.6, "$\\ell_{uv}=(1-\\alpha_{uv})\\ell_{base}+\\alpha_{uv}\\ell_{expert}$", fontsize=7.8)
    add_box(ax, 127.8, 40.5, 18.0, 9.2, "Adaptive Edge Gate\n$\\alpha_{uv}$", PALETTE["final"], fontsize=9.8)
    add_box(ax, 127.8, 22.2, 18.0, 10.0, "Final Link Logit\n$\\ell_{uv}$", PALETTE["final"], fontsize=9.7)

    add_arrow(ax, 15.3, 59.4, 23.0, 59.4)
    add_arrow(ax, 39.5, 59.4, 43.0, 59.4)
    add_arrow(ax, 61.0, 59.4, 65.5, 59.4)
    add_arrow(ax, 83.0, 59.4, 87.5, 59.4)
    add_arrow(ax, 103.3, 59.4, 107.0, 59.4)

    add_arrow(ax, 15.3, 36.8, 41.8, 36.8)
    add_arrow(ax, 62.3, 36.8, 66.5, 36.8)
    add_arrow(ax, 81.7, 36.8, 85.5, 36.8)
    add_arrow(ax, 101.7, 36.8, 103.5, 36.8)

    add_arrow(ax, 15.3, 16.6, 23.0, 16.6)
    add_arrow(ax, 38.0, 16.6, 44.5, 16.6)
    add_arrow(ax, 63.3, 16.6, 67.0, 16.6)
    add_arrow(ax, 87.0, 16.6, 90.5, 16.6)

    add_arrow(ax, 52.0, 55.0, 52.0, 41.4)
    add_poly_arrow(ax, [(98.25, 21.0), (98.25, 26.6), (58.0, 26.6), (58.0, 32.2)])

    add_poly_arrow(ax, [(117.8, 59.4), (119.0, 59.4), (119.0, 48.2), (127.8, 48.2)])
    add_poly_arrow(ax, [(106.0, 16.6), (123.8, 16.6), (123.8, 41.8), (127.8, 41.8)])
    add_poly_arrow(ax, [(118.5, 36.8), (121.6, 36.8), (121.6, 44.8), (127.8, 44.8)])
    add_arrow(ax, 136.8, 40.5, 136.8, 32.2)

    if not hide_header_text:
        ax.text(3.0, 76.0, "ASLAM-SSAF Architecture", fontsize=15.4, weight="semibold")
        ax.text(
            3.0,
            72.1,
            "Selective State and Attention Fusion for Attribute-Structure Link Prediction",
            fontsize=10.8,
        )
    save_outputs(
        fig,
        output_dir,
        dpi,
        stem=(
            "model_architecture_aslam_ssaf_aslamstyle_notext"
            if hide_header_text
            else "model_architecture_aslam_ssaf_aslamstyle"
        ),
        include_default_alias=not hide_header_text,
    )
    plt.close(fig)


def draw_ssaf_detail(output_dir: Path, dpi: int, hide_header_text: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(15.8, 8.8), dpi=240)
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 90)
    ax.axis("off")

    add_panel(ax, 2, 13, 30, 64, "Nine 64-D Edge Tokens")
    add_panel(ax, 35, 13, 59, 64, "SGSM-Attention Block (repeated twice)")
    add_panel(ax, 97, 13, 36, 64, "Pooling and Expert Paths")
    add_panel(ax, 136, 13, 22, 64, "Controlled Output", fontsize=9.2)

    add_box(ax, 5.0, 62.0, 24.0, 8.0, "Endpoint tokens (4)\n$h_u^A,h_v^A,h_u^S,h_v^S$", PALETTE["attr"], fontsize=9.2)
    add_box(ax, 5.0, 49.5, 24.0, 8.0, "Pair-summary tokens (2)\n" r"$\phi_A(r_{uv}^A),\phi_S(r_{uv}^S)$", PALETTE["pair"], fontsize=8.8)
    add_box(ax, 5.0, 37.0, 24.0, 8.0, "Cross-branch tokens (2)\n" r"$\phi_\Delta,\phi_\mu$", PALETTE["enhanced"], fontsize=9.0)
    add_box(ax, 5.0, 24.5, 24.0, 8.0, "Heuristic token (1)\n" r"$\phi_e(e_{uv}),\ e_{uv}\in\mathbb{R}^{8}$", PALETTE["input"], fontsize=9.0)
    add_note(ax, 5.0, 16.8, 24.0, 4.7, "Stack all nine tokens\n(no positional embedding or causal mask)", fontsize=7.6)

    add_box(ax, 38.0, 62.0, 15.0, 7.5, "Pre-LayerNorm", PALETTE["struct"], fontsize=9.3)
    add_box(ax, 57.0, 62.0, 16.0, 7.5, "Depthwise Conv1d\n$k=3$, groups $=64$", PALETTE["struct"], fontsize=8.5)
    add_box(ax, 77.0, 62.0, 14.0, 7.5, "Normalized-token\nresidual", PALETTE["struct"], fontsize=8.7)
    add_poly_arrow(ax, [(29.0, 19.1), (33.0, 19.1), (33.0, 65.8), (38.0, 65.8)])
    add_arrow(ax, 53.0, 65.8, 57.0, 65.8)
    add_arrow(ax, 73.0, 65.8, 77.0, 65.8)

    add_box(ax, 39.0, 47.0, 21.0, 9.5, "Forward / reverse SGSM\n" r"$g_t=\sigma(W_gz_t+b_g)$" "\n" r"$c_t=\tanh(W_cz_t+b_c)$" "\n" r"$h_t=g_tc_t+(1-g_t)h_{t-1}$", PALETTE["struct"], fontsize=7.35)
    add_box(ax, 66.0, 47.0, 24.0, 9.5, "Directional merge\n" r"$[z_t,h_t^{\rightarrow},h_t^{\leftarrow}]$" "\nLinear " r"$192\rightarrow64$", PALETTE["struct"], fontsize=8.3)
    add_poly_arrow(ax, [(80.0, 62.0), (80.0, 59.0), (49.5, 59.0), (49.5, 56.5)])
    add_poly_arrow(ax, [(88.0, 62.0), (93.0, 62.0), (93.0, 44.0), (49.5, 44.0), (49.5, 41.0)])
    add_arrow(ax, 60.0, 51.8, 66.0, 51.8)

    add_box(ax, 39.0, 33.0, 21.0, 8.0, "Four-head\nself-attention", PALETTE["enhanced"], fontsize=9.1)
    add_box(ax, 66.0, 33.0, 24.0, 8.0, "Add input + SGSM + attention\n(first residual)", PALETTE["enhanced"], fontsize=8.8)
    add_arrow(ax, 60.0, 37.0, 66.0, 37.0)
    add_poly_arrow(ax, [(78.0, 47.0), (78.0, 43.8), (85.0, 43.8), (85.0, 41.0)])

    add_box(ax, 39.0, 19.5, 21.0, 7.5, "Pre-LayerNorm FFN\n" r"$64\rightarrow128\rightarrow64$", PALETTE["enhanced"], fontsize=8.8)
    add_box(ax, 66.0, 19.5, 24.0, 7.5, "Add block state\n(second residual)", PALETTE["enhanced"], fontsize=9.0)
    add_arrow(ax, 78.0, 33.0, 78.0, 29.2)
    add_poly_arrow(ax, [(78.0, 29.2), (49.5, 29.2), (49.5, 27.0)])
    add_arrow(ax, 60.0, 23.2, 66.0, 23.2)
    add_note(ax, 39.0, 14.8, 51.0, 3.5, "Finite sequences only: $T=9$ here and $T=4$ in the structural mixer", fontsize=8.3)

    add_box(ax, 100.0, 62.0, 30.0, 8.0, "Learned token pooling\nLinear " r"$64\rightarrow1$" " + softmax sum", PALETTE["enhanced"], fontsize=9.0)
    add_arrow(ax, 94.0, 23.2, 96.0, 23.2)
    add_poly_arrow(ax, [(96.0, 23.2), (96.0, 66.0), (100.0, 66.0)])
    add_box(ax, 100.0, 48.5, 30.0, 8.0, "Nine-token expert\n" r"$[b,s_A+s_S,p]\rightarrow64\rightarrow\ell_9$", PALETTE["enhanced"], fontsize=8.6)
    add_box(ax, 100.0, 36.0, 30.0, 8.0, "Auxiliary five-token attention\nmean pool " r"$\rightarrow\ell_5$", PALETTE["enhanced"], fontsize=8.7)
    add_box(ax, 100.0, 23.5, 30.0, 8.0, "Residual expert\n" r"$[b,p,q]+b\rightarrow\ell_r$", PALETTE["enhanced"], fontsize=8.8)
    add_note(ax, 101.0, 16.8, 28.0, 4.2, r"$\ell_{expert}=(\ell_9+\ell_5+\ell_r)/3$", fontsize=8.8)
    add_arrow(ax, 115.0, 62.0, 115.0, 56.5)

    add_box(ax, 139.0, 60.5, 16.0, 8.5, "Stable base logit\n" r"$\ell_{base}$", PALETTE["pair"], fontsize=9.1)
    add_box(ax, 139.0, 46.0, 16.0, 8.5, "Edge gate " r"$[s_A,s_S,p,b]$" "\n" r"$256\rightarrow64\rightarrow1$" "\n" r"$\alpha_{uv}=\sigma(\cdot)$", PALETTE["final"], fontsize=7.8)
    add_box(ax, 139.0, 31.5, 16.0, 8.5, "Ordered logit\n" r"$(1-\alpha)\ell_{base}+\alpha\ell_{expert}$", PALETTE["final"], fontsize=8.2)
    add_box(ax, 139.0, 17.0, 16.0, 8.5, "Undirected wrapper\n" r"$[\ell_{uv}+\ell_{vu}]/2$", PALETTE["final"], fontsize=8.7)
    add_poly_arrow(ax, [(130.0, 18.9), (134.0, 18.9), (134.0, 35.8), (139.0, 35.8)])
    add_poly_arrow(ax, [(130.0, 66.0), (136.0, 66.0), (136.0, 50.2), (139.0, 50.2)])
    add_poly_arrow(ax, [(155.0, 64.8), (156.5, 64.8), (156.5, 35.8), (155.0, 35.8)])
    add_arrow(ax, 147.0, 46.0, 147.0, 40.0)
    add_arrow(ax, 147.0, 31.5, 147.0, 25.5)

    if not hide_header_text:
        ax.text(2.5, 84.0, "ASLAM-SSAF Edge-Level Fusion Detail", fontsize=15.6, weight="semibold")
        ax.text(
            2.5,
            79.8,
            "Implementation-consistent SGSM, attention, residual, pooling, expert, gate, and symmetry paths",
            fontsize=10.8,
        )
    save_outputs(
        fig,
        output_dir,
        dpi,
        stem=(
            "model_ssaf_internal_block_detail_notext"
            if hide_header_text
            else "model_ssaf_internal_block_detail"
        ),
        include_default_alias=False,
    )
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_publication_style()
    if args.variant in ("all", "journal"):
        draw_journal_architecture(args.output_dir, args.dpi, hide_header_text=args.hide_header_text)
    if args.variant in ("all", "aslam"):
        draw_aslam_architecture(args.output_dir, args.dpi, hide_header_text=args.hide_header_text)
    if args.variant in ("all", "ssaf-detail"):
        draw_ssaf_detail(args.output_dir, args.dpi, hide_header_text=args.hide_header_text)
    print(f"Saved architecture figures to: {args.output_dir}")


if __name__ == "__main__":
    main()
