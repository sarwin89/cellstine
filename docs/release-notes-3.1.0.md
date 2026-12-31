# CELLSTINE 3.1.0

This release makes CELLSTINE easier to pick up, corrects several surface, interface
and defect results, and makes large moiré searches much faster.

## Easier to use

- Every option is explained in `--help`, with units and sign conventions, and
  [Conventions and handles](conventions.md) says what the numbers mean.
- The bilayer table shows twist, cell, atoms and the signed strain in each layer.
- Guided mode checks answers as you type, keeps them when a run fails, and offers
  the next step.
- `symmetry kpath --surface` gives the in-plane path of a monolayer or slab, such as
  Γ–M–K–Γ.
- A new tutorial and usage guide use the example structures throughout.

## Corrected

- Rounded lattice vectors in a POSCAR no longer produce spurious high-symmetry
  points next to the real ones in `symmetry kpath`.
- Interface builds apply the requested stacking sense, and place slabs correctly in
  tilted cells.
- A divacancy chosen by site name uses the atoms shown for that name.
- `moire stack-search` and `stack-build` accept values for any number of layers.

If you built interfaces with `--top-stacking` or `--bottom-stacking`, or divacancies
by site name, with 3.0.x, check those structures against this version.

## Faster

- Moiré searches run 1.5 to 6 times faster than in 3.0.2 in our
  [measurements](verification.md#how-fast-it-is), with the same number of cells found. The gain is
  largest for searches with many cells, a twist range or an atom limit.
- The search is now [compared with five other codes](verification.md#compared-with-other-codes)
  on eight different bilayers: pymatgen, hetbuilder, supercell-core, Twister and CellMatch.
- Saving and reading results takes less memory.
- `moire build --workers N` builds structures in parallel.

## Changed behaviour

- Moiré searches and `adsorbate assemble` save `results.npz` instead of
  `results.json`, listed as `results_npz` in the manifest. Add
  `--results-format json` if a script needs the text file. Older JSON results can
  still be read.
- `moire search` on the command line saves every cell found. Use `--max-candidates`
  for a shorter list.

## Known limitations

- Multi-layer stacks are experimental.
- For strongly skewed bulk cells, the surface cell may not be the smallest one. Start
  from the conventional cell.
- Structures are not relaxed, and defect cells are neutral.

The full list from the code review is in the
[development records](development/optimization/release-preparation-audit.md#investigated-limitations-retained-in-the-ledger).
