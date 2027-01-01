# CELLSTINE 3.2.0

This release has a new moiré search engine. It finds the same cells as 3.1.0 and is much
faster for large cells and small twist angles.

## Faster

- The search now matches lattice vectors of the two layers and combines them, instead of
  listing the supercells of each layer first. The number of vectors grows as the square of
  the cell length; the number of supercells grows as its fourth power.
- All 229 cells of twisted graphene up to 100 Å take 0.09 s, including reading and saving,
  instead of 3.6 s. The cells between 1.0° and 1.2° up to 140 Å take 0.12 s instead of 16 s.
  Use `--symmetric` when you want only cells with the rotation axis; speed is no longer a
  reason to.
- Searches with many strained cells take about half as long, mostly because results are
  saved faster.
- `--max-candidates N`, and the 500-cell default of `Moire().find`, no longer list every
  cell first. For graphene on MoS₂ up to 80 Å, with 434,676 cells, the 500-cell shortlist
  takes about 0.3 s.
- Large searches need less memory: twisted graphene up to 300 Å now completes without
  `--symmetric`.

The [measurements](verification.md#how-fast-it-is) now include
[MLM](https://github.com/anikeya9/Multi-Layer-Moire-MLM-), a multilayer code published in
2026 ([arXiv:2605.05393](https://arxiv.org/abs/2605.05393)).

## Checked

- Four new Lean files prove the mathematics of the new search: combining matched vectors
  loses no cell within the strain limits, and the shortlist is the one the full list would
  give. As before, the proofs cover the mathematics, not the Python program. See
  [what is proved](verification.md#lean-verification-of-the-mathematics).

## Installation

From this version on, CELLSTINE is on PyPI: `python -m pip install "cellstine[all]"`.

## Changed behaviour

- A limited search saves the same cells as before, but it does not count the larger cells
  it left out. The run says so.
- Cells with equal size and strain are now ordered by twist angle. Before, rounding
  decided, so the numbers of such cells can differ from 3.1.0. Build from the results file
  of the same run.

## Corrected

- `gram.search`, called directly with lattice vectors rounded to five decimals, returned no
  cells for hexagonal layers. The command line and `Moire().find` were not affected.

## Known limitations

- A complete list of strained cells still grows very quickly with the length. Use
  `--max-candidates`, `--atoms` or `--twist` when you do not need all of them.
- The limitations listed for [3.1.0](release-notes-3.1.0.md#known-limitations) remain.
