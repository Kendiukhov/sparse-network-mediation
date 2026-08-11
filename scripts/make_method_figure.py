#!/usr/bin/env python3
"""Draw the anchored repeated-proxy construction as a vector figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "figures"

TARGET = "#3A78B4"
ANCHOR_ONE = "#D9822B"
ANCHOR_TWO = "#2A9D6F"
INK = "#222222"
MUTED = "#7A7A7A"
PANEL = "#F5F7FA"


def rounded_box(axis, xy, width, height, text, color, fontsize=10, linewidth=1.5):
    """Add one labeled rounded rectangle."""

    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.025,rounding_size=0.045",
        facecolor="white",
        edgecolor=color,
        linewidth=linewidth,
    )
    axis.add_patch(patch)
    axis.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=INK,
    )


def arrow(axis, start, end, color=MUTED, style="-|>", linewidth=1.4):
    """Add a clean directional arrow."""

    axis.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=12,
            color=color,
            linewidth=linewidth,
            shrinkA=2,
            shrinkB=2,
        )
    )


def draw_cluster(axis, center, color, label, within_edges):
    """Draw a small five-node group."""

    offsets = [(-0.25, 0.12), (-0.10, 0.30), (0.17, 0.26), (0.25, -0.02), (-0.12, -0.16)]
    positions = [(center[0] + dx, center[1] + dy) for dx, dy in offsets]
    if within_edges:
        for first, second in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (1, 4)]:
            axis.plot(
                [positions[first][0], positions[second][0]],
                [positions[first][1], positions[second][1]],
                color=color,
                linewidth=1.2,
                alpha=0.55,
                zorder=1,
            )
    x, y = zip(*positions)
    axis.scatter(x, y, s=48, color=color, edgecolor="white", linewidth=0.8, zorder=3)
    axis.text(
        center[0],
        center[1] + 0.53,
        label,
        ha="center",
        va="bottom",
        fontsize=11,
        weight="bold",
        bbox={"facecolor": PANEL, "edgecolor": "none", "pad": 1.5},
        zorder=4,
    )
    return positions


def main() -> None:
    """Build PDF and PNG versions of the method schematic."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(12.5, 5.2))
    figure.patch.set_facecolor("white")
    axis.set_xlim(0, 12.5)
    axis.set_ylim(0, 5.2)
    axis.axis("off")

    # Three conceptual panels.
    for x, width in [(0.15, 3.4), (3.78, 4.35), (8.37, 3.98)]:
        axis.add_patch(
            FancyBboxPatch(
                (x, 0.55),
                width,
                4.05,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=PANEL,
                edgecolor="#D8DEE8",
                linewidth=1.0,
            )
        )

    axis.text(1.85, 4.83, "1. Split vertices", ha="center", fontsize=13, weight="bold")
    axis.text(5.95, 4.83, "2. Build two spectral proxies", ha="center", fontsize=13, weight="bold")
    axis.text(10.35, 4.83, "3. Cross-instrument and average", ha="center", fontsize=13, weight="bold")

    target_nodes = draw_cluster(
        axis, (1.02, 2.65), TARGET, "Targets $I$\nobserve $(W,Y)$", False
    )
    anchor_one_nodes = draw_cluster(axis, (2.62, 3.43), ANCHOR_ONE, r"Anchor $S_1$", True)
    anchor_two_nodes = draw_cluster(axis, (2.62, 1.58), ANCHOR_TWO, r"Anchor $S_2$", True)

    # A small, representative set of disjoint target--anchor edges.
    for i, j in [(0, 0), (1, 1), (2, 3), (4, 4)]:
        axis.plot(
            [target_nodes[i][0], anchor_one_nodes[j][0]],
            [target_nodes[i][1], anchor_one_nodes[j][1]],
            color=ANCHOR_ONE,
            alpha=0.62,
            linewidth=1.15,
            zorder=2,
        )
    for i, j in [(0, 4), (1, 0), (3, 3), (4, 2)]:
        axis.plot(
            [target_nodes[i][0], anchor_two_nodes[j][0]],
            [target_nodes[i][1], anchor_two_nodes[j][1]],
            color=ANCHOR_TWO,
            alpha=0.62,
            linewidth=1.15,
            zorder=2,
        )
    axis.text(
        1.72,
        0.86,
        "Within a fold, the orange and green\nproxy edge sets are disjoint.",
        ha="center",
        va="center",
        fontsize=9.2,
        color=MUTED,
    )

    rounded_box(axis, (4.05, 3.42), 1.55, 0.62, r"$H_1=\mathrm{ASE}(A_{S_1S_1})$", ANCHOR_ONE, 9.8)
    rounded_box(axis, (4.05, 1.35), 1.55, 0.62, r"$H_2=\mathrm{ASE}(A_{S_2S_2})$", ANCHOR_TWO, 9.8)
    rounded_box(axis, (6.15, 3.42), 1.62, 0.62, r"$V_1=A_{IS_1}B_1$", ANCHOR_ONE, 10.2)
    rounded_box(axis, (6.15, 1.35), 1.62, 0.62, r"$V_2=A_{IS_2}B_2$", ANCHOR_TWO, 10.2)
    arrow(axis, (5.61, 3.73), (6.13, 3.73), ANCHOR_ONE)
    arrow(axis, (5.61, 1.66), (6.13, 1.66), ANCHOR_TWO)
    axis.text(5.91, 3.05, r"$E(V_k\mid\mathcal{F}_A)=\sqrt{\rho}\,Z_I R_k$", ha="center", fontsize=10.2)
    axis.text(5.91, 2.60, r"$E(F_{2i}F_{1i}^{\mathsf{T}}\mid\mathcal{F}_A)=0$", ha="center", fontsize=10.2)
    axis.text(
        5.91,
        2.17,
        "Unknown transforms $R_1$ and $R_2$ may differ.",
        ha="center",
        fontsize=9.3,
        color=MUTED,
    )

    rounded_box(
        axis,
        (8.70, 3.34),
        3.10,
        0.78,
        "Regress on $V_1$\ninstrument: $V_2$",
        TARGET,
        9.4,
    )
    rounded_box(
        axis,
        (8.70, 2.22),
        3.10,
        0.78,
        "Regress on $V_2$\ninstrument: $V_1$",
        TARGET,
        9.4,
    )
    rounded_box(
        axis,
        (9.18, 1.02),
        2.14,
        0.68,
        "Average scalar\nNDE and NIE",
        INK,
        9.4,
        1.7,
    )
    arrow(axis, (7.80, 3.72), (8.68, 3.72), ANCHOR_ONE)
    arrow(axis, (7.80, 1.67), (8.68, 2.58), ANCHOR_TWO)
    arrow(axis, (10.02, 3.36), (10.02, 3.02), TARGET)
    arrow(axis, (10.02, 2.26), (10.02, 1.73), TARGET)
    axis.text(
        6.25,
        0.18,
        r"Three-fold rotation: $G_1\!\to$ target, then $G_2$, then $G_3$  $\bullet$  every outcome is used once  $\bullet$  any failed fold fails the analysis",
        ha="center",
        va="center",
        fontsize=10.0,
        color=INK,
    )

    for suffix in ("pdf", "png"):
        figure.savefig(
            OUTPUT_DIR / f"method_schematic.{suffix}",
            bbox_inches="tight",
            dpi=240,
            metadata={"Title": "Anchored repeated-proxy IV construction"},
        )
    plt.close(figure)


if __name__ == "__main__":
    main()
