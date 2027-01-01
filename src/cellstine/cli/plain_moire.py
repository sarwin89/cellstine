"""Dependency-free parser group for moire commands."""

from __future__ import annotations

import argparse

from ..core.constants import DEFAULT_RESULTS_FORMAT, DEFAULT_SYMMETRY_TOLERANCE
from .argtypes import (
    HelpFormatter,
    add_legacy_moire_find_flag,
    parse_float_list,
    parse_float_vector,
    parse_index_spec,
    parse_nonnegative_float,
    parse_positive_float,
    parse_positive_int,
)


def add_moire_group(groups: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the dependency-free ``moire`` command group."""

    moire = groups.add_parser(
        "moire",
        formatter_class=HelpFormatter,
        help="moire supercell construction",
        description="Moire supercell construction. Run `cellstine moire` with no stage to start the guided workflow.",
    )
    moire_sub = moire.add_subparsers(dest="stage")

    moire_find = moire_sub.add_parser(
        "search",
        formatter_class=HelpFormatter,
        help="find commensurate supercells of two layers",
        description=(
            "Find every supercell in which two layers are commensurate, up to a chosen cell length and "
            "strain. The twist angle is an output: each cell found is listed with its angle, size and "
            "strain. Lengths are in angstrom, angles in degrees, strains are fractions (0.01 = 1%). A "
            "positive twist turns the top layer counter-clockwise relative to the bottom one."
        ),
        epilog=(
            "examples:\n"
            "  twisted bilayer graphene, exactly commensurate angles only:\n"
            "    cellstine moire search graphene.vasp graphene.vasp --length 30 --rigid\n"
            "  near the magic angle (use --symmetric for large cells):\n"
            "    cellstine moire search graphene.vasp graphene.vasp --length 140 --rigid --symmetric --twist 1.0:1.2\n"
            "  graphene on MoS2, at most 1% strain in each layer:\n"
            "    cellstine moire search graphene.vasp mos2.vasp --length 30 --strain 0.01"
        ),
    )
    moire_find.add_argument("top_poscar", help="POSCAR of the layer on top")
    moire_find.add_argument("bottom_poscar", help="POSCAR of the layer at the bottom")
    moire_find.add_argument("--length", dest="max_length", type=parse_positive_float, required=True, help="longest moire lattice vector allowed, in angstrom")
    moire_find.add_argument("--rigid", action="store_true", help="no strain at all: only exactly commensurate angles, as for a twisted homobilayer")
    moire_find.add_argument("--strain", type=parse_nonnegative_float, default=None, help="largest principal strain allowed in EACH layer, as a fraction; 0.01 lets each layer stretch or compress by 1%%, so lattices mismatched by up to about 2%% can match")
    moire_find.add_argument("--top-strain", type=parse_nonnegative_float, default=None, help="largest strain allowed in the top layer (use with --bottom-strain); --bottom-strain 0 keeps a substrate unstrained")
    moire_find.add_argument("--bottom-strain", type=parse_nonnegative_float, default=None, help="largest strain allowed in the bottom layer (use with --top-strain)")
    moire_find.add_argument("--min-length", type=parse_positive_float, default=None, help="skip cells whose shorter moire vector is below this, in angstrom")
    moire_find.add_argument("--atoms", dest="max_atoms", type=int, default=None, help="largest number of atoms in the bilayer cell")
    moire_find.add_argument("--max-candidates", type=parse_positive_int, default=None, help="save only about this many cells: the smallest ones, plus every cell for which no other is both smaller and less strained; much faster than listing all when there are very many; default saves all")
    moire_find.add_argument("--results-format", choices=("json", "npz", "npz-compressed"), default=DEFAULT_RESULTS_FORMAT, help="file format of the saved cells: npz (default), readable json, or npz-compressed; build and view read all three")
    moire_find.add_argument("--max-cell-aspect-ratio", type=parse_positive_float, default=12.0, help="largest ratio of the two moire vector lengths")
    moire_find.add_argument("--twist", default=None, help="only list twist angles of this magnitude, in degrees, e.g. 1.0:1.2, :14 or 9:")
    moire_find.add_argument("--min-cell-angle", type=parse_positive_float, default=25.0, help="smallest angle between the two moire vectors, in degrees")
    moire_find.add_argument("--max-cell-angle", type=parse_positive_float, default=155.0, help="largest angle between the two moire vectors, in degrees")
    moire_find.add_argument(
        "--symmetry-tolerance",
        type=parse_positive_float,
        default=DEFAULT_SYMMETRY_TOLERANCE,
        help=(
            "relative tolerance on the lattice vectors when finding each layer's point group; "
            "raise it for a relaxed cell that is only approximately hexagonal or square"
        ),
    )
    moire_find.add_argument("--symmetric", action="store_true", help="only cells that keep the common 3/6-fold or 4-fold rotation of two hexagonal or two square layers; much faster for small twist angles, and strain is then biaxial")
    moire_find.add_argument(
        "--keep-layer-cells",
        action="store_true",
        help=(
            "do not reduce each layer to its primitive in-plane cell first; use this when the input "
            "supercell matters, e.g. for a charge-density wave, magnetic order or a defect"
        ),
    )
    moire_find.add_argument("--progress", action="store_true", help="show progress while searching")
    moire_find.add_argument("--preview-limit", type=int, default=10, help="number of cells to print, smallest first; 0 prints none")
    for flag in (
        "--nindex", "--min-angle", "--max-angle", "--angle-step", "--angles",
        "--angle-length-tolerance", "--angle-strain-tolerance", "--angle-merge-tolerance",
        "--vector-tolerance", "--vector-strain-tolerance", "--candidate-tolerance",
        "--strain-tolerance", "--max-search-angles", "--matrix-values", "--matrix-layer",
        "--matrix-match-mode", "--workers", "--max-pair-matches", "--top-c-repeat",
        "--bottom-c-repeat", "--prestrain-top-mode", "--prestrain-top-value",
        "--prestrain-top-axis", "--prestrain-bottom-mode", "--prestrain-bottom-value",
        "--prestrain-bottom-axis",
    ):
        add_legacy_moire_find_flag(moire_find, flag)
    for flag in ("--fold-symmetry", "--allow-slivers", "--no-cull", "--no-reduce"):
        add_legacy_moire_find_flag(moire_find, flag, takes_value=False)

    moire_findn = moire_sub.add_parser(
        "stack-search",
        formatter_class=HelpFormatter,
        help="experimental: find commensurate supercells of three or more layers",
        description=(
            "Experimental N-layer search: search commensurate cells for a rigid base layer "
            "with one or more upper layers. "
            "Every upper layer is matched to the unstrained base layer, and the cell common to all of "
            "them is then found exactly. The result format may still change."
        ),
    )
    moire_findn.add_argument("base_poscar", help="POSCAR of the bottom layer, which is kept unstrained")
    moire_findn.add_argument("upper_poscars", nargs="+", help="one POSCAR per upper layer, bottom to top")
    moire_findn.add_argument("--length", dest="max_length", type=parse_positive_float, required=True, help="longest in-plane lattice vector allowed, in angstrom")
    moire_findn.add_argument(
        "--layer-strains",
        type=parse_float_list,
        default=None,
        help="largest strain allowed in each upper layer, bottom to top, as fractions, e.g. 0.01,0.02; the bottom layer is never strained",
    )
    moire_findn.add_argument("--layer-strain", type=parse_nonnegative_float, default=0.02, help="largest strain allowed in every upper layer, as a fraction")
    moire_findn.add_argument("--min-length", type=parse_positive_float, default=None, help="minimum in-plane supercell length in angstrom")
    moire_findn.add_argument("--atoms", dest="max_atoms", type=int, default=2000, help="maximum atoms allowed in the whole stack")
    moire_findn.add_argument("--max-pair-atoms", type=int, default=None, help="maximum atoms allowed in each base-upper pair candidate")
    moire_findn.add_argument("--max-cell-aspect-ratio", type=parse_positive_float, default=12.0, help="maximum in-plane supercell aspect ratio")
    moire_findn.add_argument("--min-cell-angle", type=parse_positive_float, default=25.0, help="minimum in-plane supercell angle in degrees")
    moire_findn.add_argument("--max-cell-angle", type=parse_positive_float, default=155.0, help="maximum in-plane supercell angle in degrees")
    moire_findn.add_argument("--per-layer-limit", type=int, default=40, help="pair candidates kept per upper layer before combining")
    moire_findn.add_argument("--max-candidates", type=int, default=200, help="maximum multi-layer candidates to record")
    moire_findn.add_argument(
        "--keep-layer-cells",
        action="store_true",
        help=(
            "search on the layer cells exactly as given instead of first folding every layer, base "
            "included, onto its own in-plane primitive cell; a supercell input then yields the "
            "coarser, larger stacks that cell allows"
        ),
    )
    moire_findn.add_argument("--preview-limit", type=int, default=10, help="number of candidates to print after the search; use 0 to hide")

    moire_maken = moire_sub.add_parser(
        "stack-build",
        formatter_class=HelpFormatter,
        help="experimental: write POSCARs of cells found by stack-search",
        description=(
            "Experimental: write POSCARs of the cells found by stack-search. The result format may "
            "still change."
        ),
    )
    moire_maken.add_argument("results_file", help="results file or manifest.json written by the search")
    moire_maken.add_argument("--indexes", "--indices", dest="indexes", type=parse_index_spec, required=True, help="comma-separated indices or ranges, e.g. 1,3-5")
    moire_maken.add_argument(
        "--interlayers",
        type=parse_float_list,
        default=None,
        help="gap in angstrom above each layer, bottom to top; a single value applies to every gap",
    )
    moire_maken.add_argument("--interlayer-distance", type=float, default=3.35, help="gap used for every layer separation in angstrom")
    moire_maken.add_argument(
        "--vacuum",
        type=float,
        default=None,
        help="total vacuum in angstrom, split equally above and below the stack; "
        "the default keeps the longer input c vector",
    )
    moire_maken.add_argument("--output-dir", default=None, help="folder for the POSCARs (default: a new folder in output/)")

    moire_make = moire_sub.add_parser("build", formatter_class=HelpFormatter, help="write POSCARs of cells found by search")
    moire_make.add_argument("results_file", help="results file or manifest.json written by the search")
    moire_make.add_argument("--indexes", "--indices", dest="indexes", type=parse_index_spec, required=True, help="idx numbers from the search table, e.g. 1,3-5")
    moire_make.add_argument("--interlayer-distance", type=float, default=3.35, help="distance along the normal from the highest atom of the bottom layer to the lowest atom of the top layer, in angstrom")
    moire_make.add_argument(
        "--vacuum",
        type=float,
        default=None,
        help="total vacuum in angstrom, split equally above and below the stack; "
        "the default keeps the longer input c vector",
    )
    moire_make.add_argument("--workers", type=int, default=1, help="number of structures to build in parallel")
    moire_make.add_argument("--parallel-backend", choices=("process", "thread"), default="process",
                            help="run the parallel builds as processes (default) or threads")
    moire_make.add_argument("--output-dir", default=None, help="folder for the POSCARs (default: a new folder in output/)")

    moire_translate = moire_sub.add_parser("shift", formatter_class=HelpFormatter, help="slide the top layer to another registry, e.g. AA to AB")
    moire_translate.add_argument("poscar_path", help="POSCAR of the stacked bilayer")
    moire_translate.add_argument("--shift-cart", type=parse_float_vector, default=None, help="sliding vector in Cartesian coordinates, x,y in angstrom")
    moire_translate.add_argument("--shift-direct", type=parse_float_vector, default=None, help="sliding vector in direct (fractional) coordinates of the stacked cell, u,v")

    moire_visualize = moire_sub.add_parser(
        "view",
        formatter_class=HelpFormatter,
        help="plot the cells found: strain, twist angle and size",
        description=(
            "Plot moire search results. The default is a Matplotlib PNG summary with labelled axes, "
            "legends, strain-vs-angle, atom-count, ranking, and angle-distribution panels. "
            "Use --plotly when you specifically want the optional interactive 3D HTML viewer."
        ),
    )
    moire_visualize.add_argument("results_file", help="results file or manifest.json written by the search")
    moire_visualize.add_argument("--indices", "--indexes", dest="indices", type=parse_index_spec, default=None, help="comma-separated indices or ranges, e.g. 1,3-5; the default plots every candidate")
    moire_visualize.add_argument("--interlayer", "--interlayer-distance", dest="interlayer", type=float, default=3.35, help="layer separation used in the drawing, in angstrom")
    moire_visualize.add_argument("--output", default=None, help="output PNG path by default, or HTML path with --plotly")
    moire_visualize.add_argument("--plotly", action="store_true", help="write the optional interactive 3D HTML viewer instead of the default Matplotlib PNG")
    moire_visualize.add_argument("--show", action="store_true", help="also open the Matplotlib window after saving when a GUI backend is available")
