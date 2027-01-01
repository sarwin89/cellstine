# Documentation

Start here:

- [Tutorial](quickstart.md): every workflow with the example structures
- [The guide as a PDF](CELLSTINE-guide.pdf), to read or share
- [Conventions and handles](conventions.md): twist sign, strain, registry, *k*-space and tolerances

One page per task:

- [Moiré bilayers](workflows/moire.md)
- [Surfaces and interfaces](workflows/interface.md)
- [Adsorbates](workflows/adsorbate.md)
- [Defects](workflows/defect.md)
- [Symmetry, *k*-meshes and band paths](workflows/symmetry.md)

Reference:

- [Command line and guided mode](cli.md)
- [Usage guide](../USAGE_GUIDE.md), including the Python interface
- Release notes for [3.2.0](release-notes-3.2.0.md) and [3.1.0](release-notes-3.1.0.md), and the [changelog](../CHANGELOG.md)

How it works:

- [Algorithms](technical/algorithms.md)
- [The moiré search](../src/cellstine/moire/MOIRE_SEARCH.md) and
  [twisted hexagonal bilayers](../src/cellstine/moire/TWISTED_BILAYER.md)
- [Speed and verification](verification.md): timings, and the Lean proofs of the mathematics
- [Search and build performance](moire-performance.md)

Some technical notes cite Lean proofs by file name. Those files are in
[`proofs/`](../proofs/README.md) and are not needed to run CELLSTINE.

[`development/`](development/README.md) holds maintainers' records: architecture,
roadmap, the release checklist and the function-by-function review.
