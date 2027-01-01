# Changelog

Dates are those of the release tags.

## 3.1.0 (unreleased)

See the [release notes](docs/release-notes-3.1.0.md).

- Added: `symmetry kpath --surface`, parallel `moire build --workers`,
  `--results-format`, a CO example, a tutorial and a conventions page.
- Changed: moiré results are saved as NPZ by default; the command line saves every
  cell found; the bilayer table shows signed strains per layer.
- Fixed: spurious high-symmetry points from rounded lattice vectors, interface
  stacking and placement in tilted cells, atom choice for divacancies picked by site
  name, per-layer values for stacks of four or more layers.
- Performance: moiré searches 1.5 to 6 times faster than 3.0.2; also periodic geometry,
  surface sites and divacancies.
- Added `benchmarks/compare_codes.py`, which compares the search with pymatgen, hetbuilder,
  supercell-core, Twister and CellMatch.
- Added the Lean proofs of the mathematics in `proofs/`, compiled on GitHub when they change.

## 3.0.2 (2026-09-04)

- Tests that need the external Lean files are skipped when those files are absent.

## 3.0.1 (2026-09-04)

- Packaging fixes and wider tests of the command line.

## 3.0.0 (2026-09-03)

- New moiré search in which the twist angle is an output instead of a scanned
  parameter.
- Renamed commands: `moire find`, `make`, `translate` and `visualize` became
  `search`, `build`, `shift` and `view`. The
  [command line page](docs/cli.md#migration-table) lists all of them.
