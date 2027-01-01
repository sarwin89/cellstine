"""Draw the figures of the guide from structures and searches made by CELLSTINE.

    python docs/guide/figures.py
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from cellstine import Moire
from cellstine.io.native import read_poscar
from cellstine.moire.search.results import read_results

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "input" / "examples"
IMAGES = ROOT / "docs" / "images"
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"

plt.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "savefig.dpi": 200})


def search(top, bottom, **limits):
    run = Moire().find(top_poscar=str(EXAMPLES / top), bottom_poscar=str(EXAMPLES / bottom), preview_limit=0, max_candidates=None, **limits)
    return run, read_results(run.artifacts["results_npz"])["candidates"]


def build(run, cell, **options):
    made = Moire().make(results_file=str(run.manifest_path), indexes=[cell["index"]], **options)
    return read_poscar(made.artifacts["structures"][0])


def cartesian(structure):
    return structure.positions_direct @ structure.lattice


def bonds(points, longest):
    """Pairs of points closer than ``longest``, found on a grid."""

    order = np.argsort(points[:, 0])
    points = points[order]
    segments = []
    for i, point in enumerate(points):
        stop = np.searchsorted(points[:, 0], point[0] + longest, side="right")
        near = points[i + 1 : stop]
        close = near[np.linalg.norm(near - point, axis=1) < longest]
        segments += [(point, other) for other in close]
    return segments


def twisted_graphene():
    """Top view of the 3.15 degree cell, repeated, with one moire cell outlined."""

    run, cells = search("graph.vasp", "graph.vasp", max_length=50.0, top_strain=0.0, bottom_strain=0.0,
                        min_twist_angle_deg=3.1, max_twist_angle_deg=3.2, symmetric=True)
    cell = cells[0]
    structure = build(run, cell, interlayer_distance=3.35, vacuum=15.0)
    a, b = structure.lattice[0, :2], structure.lattice[1, :2]
    atoms = cartesian(structure)
    middle = 0.5 * (atoms[:, 2].min() + atoms[:, 2].max())
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    corner = -0.5 * (a + b)
    for upper, color, width in ((False, ORANGE, 0.55), (True, BLUE, 0.55)):
        layer = atoms[(atoms[:, 2] > middle) == upper][:, :2]
        tiled = np.concatenate([layer + i * a + j * b for i in range(-4, 5) for j in range(-4, 5)]) + corner
        tiled = tiled[(np.abs(tiled[:, 0]) < 78) & (np.abs(tiled[:, 1]) < 32)]
        ax.add_collection(LineCollection(bonds(tiled, 1.6), colors=color, linewidths=width, alpha=0.85))
    outline = np.array([corner, corner + a, corner + a + b, corner + b, corner])
    ax.plot(*outline.T, color=INK, linewidth=1.6)
    ax.set_xlim(-75, 75)
    ax.set_ylim(-30, 30)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(IMAGES / "twisted-bilayer-graphene.png", dpi=170)
    plt.close(fig)
    return cell


def strain_against_size():
    """Every graphene/MoS2 cell up to 40 Ang, with the best trade-offs marked."""

    _, cells = search("graph.vasp", "mos2.vasp", max_length=40.0, top_strain=0.01, bottom_strain=0.01)
    atoms = np.array([cell["atom_count"] for cell in cells])
    strain = np.array([100 * max(abs(value) for value in cell["top_layer_strain"]) for cell in cells])
    best = np.array([cell["pareto_optimal"] for cell in cells])
    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    ax.scatter(atoms[~best], strain[~best], s=5, color=MUTED, alpha=0.35, linewidths=0, label="all cells found")
    order = np.argsort(atoms[best])
    ax.plot(atoms[best][order], strain[best][order], color=BLUE, linewidth=1, alpha=0.6)
    ax.scatter(atoms[best], strain[best], s=34, color=BLUE, edgecolors="white", linewidths=0.8, zorder=3,
               label="marked * in the table")
    ax.set_xlabel("atoms in the cell")
    ax.set_ylabel("largest strain in each layer (%)")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, None)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.3)
    fig.tight_layout()
    fig.savefig(IMAGES / "strain-against-size.png")
    plt.close(fig)
    return len(cells), int(best.sum())


def side_view():
    """Graphene on MoS2 seen from the side, with the distances the options set."""

    run, cells = search("graph.vasp", "mos2.vasp", max_length=12.0, top_strain=0.01, bottom_strain=0.01)
    gap, vacuum = 3.3, 12.0
    structure = build(run, cells[0], interlayer_distance=gap, vacuum=vacuum)
    atoms = cartesian(structure)
    species = np.repeat(np.array(structure.species), structure.counts)
    low, high = atoms[:, 2].min(), atoms[:, 2].max()
    sulfur_top = atoms[species == "S"][:, 2].max()
    carbon = atoms[species == "C"][:, 2].min()
    height = structure.lattice[2, 2]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    shades = {"C": (INK, 26, "C"), "S": (ORANGE, 46, "S"), "Mo": (BLUE, 80, "Mo")}
    for name, (color, size, label) in shades.items():
        chosen = atoms[species == name]
        tiled = np.concatenate([chosen + i * structure.lattice[0] for i in range(-1, 3)])
        tiled = tiled[(tiled[:, 0] > 0) & (tiled[:, 0] < 17)]
        ax.scatter(tiled[:, 0], tiled[:, 2], s=size, color=color, edgecolors="white", linewidths=0.6, label=label, zorder=3)
    def measure(x, bottom, top, text):
        ax.annotate("", (x, bottom), (x, top), arrowprops={"arrowstyle": "<->", "color": INK, "linewidth": 0.8, "shrinkA": 0, "shrinkB": 0})
        ax.text(x + 0.4, 0.5 * (bottom + top), text, va="center", fontsize=8.5)
    for z in (sulfur_top, carbon):
        ax.plot([17, 19.2], [z, z], color=MUTED, linewidth=0.6)
    measure(18.6, sulfur_top, carbon, "interlayer distance")
    for z in (0, height):
        ax.plot([-0.5, 19.2], [z, z], color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
    measure(18.6, 0, low, "half the vacuum")
    measure(18.6, high, height, "half the vacuum")
    ax.set_xlim(-0.5, 28)
    ax.set_ylim(-0.6, height + 0.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.97, 0.5), title="atoms", handletextpad=0.2)
    fig.tight_layout()
    fig.savefig(IMAGES / "side-view.png")
    plt.close(fig)


def scaling():
    """Time and cells found against the longest moire vector, for each code."""

    saved = json.loads((ROOT / "benchmarks" / "results" / "compare_codes.json").read_text(encoding="utf-8"))
    looks = {"CELLSTINE": ("#257de0", "o"), "CELLSTINE, 500 cells": ("#257de0", "."), "pymatgen": ("#f47230", "s"), "hetbuilder": ("#00b894", "^"),
             "supercell-core": ("#f2a600", "D"), "MLM": ("#7c4dff", "P"), "Twister": ("#ee7fac", "v"), "CellMatch": ("#008a17", "X")}
    pairs = {"twisted graphene": "Twisted graphene, no strain", "graphene / MoS2": "Graphene on MoS$_2$, strain up to 2%"}
    figure, axes = plt.subplots(2, 2, figsize=(6.9, 5.0), sharex="col", gridspec_kw={"height_ratios": [1.35, 1]})
    for column, (pair, title) in enumerate(pairs.items()):
        above, below = axes[0, column], axes[1, column]
        runs = sorted((float(label.partition(" @ ")[2]), brief) for label, brief in saved.items()
                      if label.startswith(pair + " @ "))
        for code, (colour, marker) in looks.items():
            done = [(length, brief["codes"][code]) for length, brief in runs
                    if brief["codes"].get(code, {}).get("status") == "ok"]
            style = {"color": colour, "marker": marker, "markersize": 5.5, "linewidth": 2 if code == "CELLSTINE" else 1.4,
                     "linestyle": "--" if "500" in code else "-",
                     "markeredgecolor": "white", "markeredgewidth": 0.6, "zorder": 5 if code == "CELLSTINE" else 3}
            lengths = [length for length, _ in done]
            above.plot(lengths, [row["seconds"] for _, row in done], label=code, **style)
            shown = [(length, row["found"]) for length, row in done if row["found"]]
            below.plot([x for x, _ in shown], [y for _, y in shown], **style)
        above.axhline(600, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
        above.annotate("limit: 10 minutes", (above.get_xlim()[1], 600), xytext=(0, 3), textcoords="offset points",
                       ha="right", fontsize=7.5, color=MUTED)
        above.set_title(title, fontsize=9, loc="left")
        for axis in (above, below):
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.grid(True, which="major", color="#e6e6e6", linewidth=0.6)
            axis.set_axisbelow(True)
        ticks = [length for length, _ in runs if len(runs) < 9 or length not in (15, 80, 150)]
        below.set_xticks(ticks, [f"{x:g}" for x in ticks])
        below.minorticks_off()
        below.set_xlabel(r"longest moir\'e vector ($\mathrm{\AA}$)".replace("\\'e", "\u00e9"))
    axes[0, 0].set_ylabel("time (s)")
    axes[1, 0].set_ylabel("distinct cells found")
    figure.legend(*axes[0, 1].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=8,
                  handlelength=2.2, columnspacing=1.6)
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    figure.savefig(IMAGES / "scaling.png")
    plt.close(figure)


def main() -> None:
    IMAGES.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        home = os.getcwd()
        os.chdir(folder)
        try:
            cell = twisted_graphene()
            print("twisted graphene", round(cell["angle_deg"], 3), "deg", cell["atom_count"], "atoms", round(cell["moire_a"], 2), "Ang")
            print("cells, best", strain_against_size())
            side_view()
            scaling()
        finally:
            os.chdir(home)


if __name__ == "__main__":
    main()
