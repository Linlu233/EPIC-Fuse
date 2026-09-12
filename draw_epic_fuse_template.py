from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


COLORS = {
    "panel": "#FCFCFD",
    "panel_edge": "#9BA5B1",
    "input": "#F1F3F5",
    "attribute": "#D9E7F5",
    "structure": "#DCEEE2",
    "pair": "#F7E8C8",
    "expert": "#E2F0D9",
    "fusion": "#F5D7CF",
    "eval": "#E6E9F2",
    "ink": "#20252B",
    "muted": "#5E6977",
}


def panel(ax, x: float, y: float, width: float, height: float, title: str, fontsize: float = 9.4) -> None:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=1.3",
        linewidth=1.0,
        linestyle=(0, (4, 2)),
        edgecolor=COLORS["panel_edge"],
        facecolor=COLORS["panel"],
        zorder=0,
    )
    ax.add_patch(patch)
    ax.text(
        x + 1.8,
        y + height - 2.0,
        title,
        ha="left",
        va="top",
        fontsize=fontsize,
        weight="semibold",
        color=COLORS["ink"],
        zorder=4,
    )


def box(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    color: str,
    fontsize: float = 8.6,
    linestyle: str = "-",
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=1.0",
        linewidth=1.0,
        linestyle=linestyle,
        edgecolor=COLORS["ink"],
        facecolor=color,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=COLORS["ink"],
        zorder=4,
    )


def arrow(ax, start: tuple[float, float], end: tuple[float, float], dashed: bool = False) -> None:
    style = (0, (3, 2)) if dashed else "-"
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=1.05,
            linestyle=style,
            color=COLORS["ink"],
            shrinkA=0.2,
            shrinkB=0.2,
            zorder=2,
        )
    )


def elbow(ax, points: list[tuple[float, float]], dashed: bool = False) -> None:
    xs, ys = zip(*points)
    ax.plot(
        xs,
        ys,
        color=COLORS["ink"],
        linewidth=1.05,
        linestyle=(0, (3, 2)) if dashed else "-",
        solid_capstyle="butt",
        zorder=2,
    )
    arrow(ax, points[-2], points[-1], dashed=dashed)


def main() -> None:
    output_dir = Path("output/pdf")
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(16.0, 9.0), dpi=240)
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 92)
    ax.axis("off")

    ax.text(3, 89.5, "EPIC-Fuse Architecture", fontsize=16.5, weight="semibold", color=COLORS["ink"])
    ax.text(
        3,
        86.7,
        "Edge-Centric Pair Interaction and Controlled Fusion for Symmetry-Aware Link Prediction",
        fontsize=9.8,
        color=COLORS["muted"],
    )

    panel(ax, 2, 5, 20, 78, "Inputs", fontsize=9.0)
    panel(ax, 24, 48, 71, 35, "Dual-view node representation", fontsize=9.0)
    panel(ax, 24, 5, 71, 39, "Candidate-edge construction", fontsize=9.0)
    panel(ax, 98, 5, 60, 78, "Edge-centric interaction and controlled fusion", fontsize=9.0)

    box(ax, 5, 72, 14, 6, "Node features\n$X$", COLORS["input"], 8.7)
    box(ax, 5, 60, 14, 6, "Graph topology\n$A$", COLORS["input"], 8.7)
    box(ax, 5, 48, 14, 6, "Candidate pair\n$(u,v)$", COLORS["input"], 8.3)
    box(ax, 5, 36, 14, 7, "Train-only\n$\\hat q_{uv}\\in\\mathbb{R}^{8}$", COLORS["input"], 7.7)
    ax.text(4.5, 31.5, "CN, Jaccard, AA, RA, PA, $d_u$, $d_v$, cosine", fontsize=6.0, color=COLORS["muted"])

    box(ax, 27, 72, 15, 6, "Attribute encoder\nMLP", COLORS["attribute"], 8.4)
    box(ax, 46, 72, 14, 6, "$H^A$", COLORS["attribute"], 10.2)
    arrow(ax, (19, 75), (27, 75))
    arrow(ax, (42, 75), (46, 75))

    box(ax, 27, 55, 15, 6, "Residual\nGCN", COLORS["structure"], 8.3)
    box(ax, 46, 55, 17, 6, "Local-global\nGATv2 + GCN", COLORS["structure"], 8.0)
    box(ax, 67, 55, 14, 6, "Bi-directional\nshort gated mixer", COLORS["structure"], 7.6)
    box(ax, 85, 55, 8, 6, "Node fusion\n+ residual", COLORS["structure"], 7.0)
    box(ax, 85, 65, 8, 6, "$H^S$", COLORS["structure"], 10.0)
    arrow(ax, (19, 63), (27, 58))
    arrow(ax, (42, 58), (46, 58))
    arrow(ax, (63, 58), (67, 58))
    arrow(ax, (81, 58), (85, 58))
    arrow(ax, (89, 61), (89, 65))
    ax.text(67.0, 51.1, "$[H^{S,0},\\ldots,H^{S,L}]$", fontsize=7.1, color=COLORS["muted"])

    box(ax, 27, 27, 23, 7, "Pair composition $\\psi$\n$[u,v,|u-v|,u\\odot v,\\hat q]$", COLORS["pair"], 7.8)
    box(ax, 55, 27, 18, 7, "$p^a_{uv},p^s_{uv}$\n$\\rightarrow c^a,c^s,\\ell_a,\\ell_s$", COLORS["pair"], 7.2)
    box(ax, 78, 27, 13, 7, "Base gate\n$\\rightarrow b_{uv}$", COLORS["pair"], 7.5)
    arrow(ax, (19, 51), (27, 31))
    arrow(ax, (19, 39), (27, 31))
    elbow(ax, [(60, 72), (60, 40), (38, 34)], dashed=True)
    elbow(ax, [(89, 68), (89, 40), (40, 34)], dashed=True)
    arrow(ax, (50, 30.5), (55, 30.5))
    arrow(ax, (73, 30.5), (78, 30.5))

    box(ax, 101, 72, 17, 6, "Base scorer\n$\\ell_{base}$", COLORS["pair"], 8.1)
    arrow(ax, (91, 30.5), (101, 75))

    box(ax, 101, 58, 17, 7, "Five-token path $U_{uv}$\n$\\rightarrow$ attention", COLORS["expert"], 7.5)
    box(ax, 121, 58, 16, 7, "$c^{attn}_{uv},\\ell_{attn}$", COLORS["expert"], 7.9)
    arrow(ax, (91, 30.5), (101, 61.5))
    arrow(ax, (118, 61.5), (121, 61.5))

    box(ax, 101, 44, 17, 7, "Nine-token path $T_{uv}$\n$\\times 2$ gated state-attention", COLORS["expert"], 7.0)
    box(ax, 121, 44, 16, 7, "$c^{pair}_{uv},\\ell_{pair}$", COLORS["expert"], 7.9)
    arrow(ax, (91, 30.5), (101, 47.5))
    arrow(ax, (118, 47.5), (121, 47.5))
    ax.text(101.5, 41.8, "$[a_u,a_v,s_u,s_v,c^a,c^s,c^\\Delta,c^\\mu,c^q]$", fontsize=5.8, color=COLORS["muted"])

    box(ax, 121, 30, 16, 7, "Residual expert\n$[b,c^{pair},c^{attn}]$", COLORS["expert"], 7.5)
    box(ax, 121, 20, 16, 6, "$\\ell_{expert}=\\frac{\\ell_{attn}+\\ell_{pair}+\\ell_{res}}{3}$", COLORS["expert"], 6.4)
    elbow(ax, [(129, 72), (139, 72), (139, 33.5), (137, 33.5)], dashed=True)
    arrow(ax, (129, 51), (129, 37))
    arrow(ax, (129, 58), (129, 37))
    arrow(ax, (129, 30), (129, 26))

    box(ax, 101, 20, 16, 7, "Edge gate\n$\\alpha_{uv}=\\sigma\\phi( c^a,c^s,c^{pair},b )$", COLORS["fusion"], 6.6)
    box(ax, 139, 29, 16, 8, "Ordered logit\n$\\ell_{uv}=(1-\\alpha)\\ell_{base}+\\alpha\\ell_{expert}$", COLORS["fusion"], 6.9)
    elbow(ax, [(118, 75), (139, 75), (139, 37)], dashed=True)
    arrow(ax, (137, 23), (139, 33))
    elbow(ax, [(117, 23.5), (128, 23.5), (128, 31), (139, 31)], dashed=True)
    ax.text(127.0, 25.0, "$\\alpha_{uv}$", fontsize=6.2, color=COLORS["muted"])

    box(ax, 139, 18, 16, 7, "Train: joint\n3-head BCEWithLogits\n$(\\ell_a,\\ell_s,\\ell_{uv})$", COLORS["fusion"], 6.9)
    arrow(ax, (147, 29), (147, 25))
    ax.text(140.2, 16.2, "$L=\\frac{1}{3}(L_a+L_s+L_{fused})$", fontsize=6.4, color=COLORS["muted"])

    box(ax, 139, 7, 16, 7, "Eval only: reverse\n$\\ell^{sym}_{uv}=(\\ell_{uv}+\\ell_{vu})/2$", COLORS["eval"], 7.2, linestyle=(0, (3, 2)))
    arrow(ax, (147, 18), (147, 14), dashed=True)
    ax.text(139.4, 5.6, "$p^{sym}=\\sigma(\\ell^{sym})$", fontsize=6.3, color=COLORS["muted"])

    ax.text(2.8, 2.0, "Blue/green: node encoders  |  Gold: base path  |  Light green: edge experts  |  Pink: controlled fusion  |  Dashed: evaluation-only", fontsize=6.8, color=COLORS["muted"])

    fig.savefig(output_dir / "epic_fuse_architecture_sample.png", dpi=600, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(output_dir / "epic_fuse_architecture_sample.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


if __name__ == "__main__":
    main()
