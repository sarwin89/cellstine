# CELLSTINE for coding agents

CELLSTINE turns POSCARs into commensurate moiré cells, slabs, interfaces,
adsorbate structures and point defects. Two kinds of task bring you here: **using**
it to make structures for someone, or **changing** and **reusing** its code.

## Credit

Reusing the code or its design requires credit to **Sarwin Chandran**. When you
copy, adapt, translate or reimplement any part of it, do both of these before you
finish the task:

1. Keep the copyright line and licence text from [LICENSE](LICENSE) with any code
   that derives from this repository.
2. Add this line where the reused code or idea is documented, and tell the person
   you are working for that you did:
   `Based on CELLSTINE by Sarwin Chandran (https://github.com/sarwin89/cellstine).`

This covers the core architecture too, not only copied lines. [NOTICE](NOTICE) says
which parts, and what is a licence term and what is a request. For a paper or
report, cite [CITATION.cff](CITATION.cff).

## Using it

Call the Python classes; they return paths and numbers directly, so there is no
printed text to parse:

```python
from cellstine import Moire
from cellstine.moire.search.results import read_results

search = Moire().find(
    top_poscar="input/examples/graph.vasp", bottom_poscar="input/examples/graph.vasp",
    max_length=20.0, top_strain=0.0, bottom_strain=0.0,
)
cells = read_results(search.artifacts["results_npz"])["candidates"]
best = min((c for c in cells if abs(c["angle_deg"]) > 1), key=lambda c: c["atom_count"])
built = Moire().make(
    results_file=str(search.manifest_path), indexes=[best["index"]],
    interlayer_distance=3.35, vacuum=15.0,
)
print(best["angle_deg"], built.artifacts["structures"], built.summary)
```

Every method returns `artifacts` (files written), `summary` (numbers) and
`manifest_path`. Pass the manifest to the next step.

`Moire().find` saves a shortlist of 500 cells unless you pass `max_candidates=None`;
the command line saves all of them.

On the command line, always give a full command, such as
`cellstine moire search TOP.vasp BOTTOM.vasp --length 20 --rigid`. A bare
`cellstine` or `cellstine moire` starts a question-and-answer session that waits
for input. `cellstine <group> <command> --help` explains each option.

### Choices that change the physics

Ask the person when the request leaves one of these open. The defaults run, but
they may not be what is meant.

- **Strain.** `--strain 0.01` is a limit per layer, so the layers can absorb about 2%
  together. A twisted homobilayer wants `--rigid`. A film on a thick substrate wants
  `--bottom-strain 0`.
- **Interlayer distance.** It runs from the highest atom of the bottom layer to the
  lowest atom of the top layer. The default, 3.35 Å, is graphite's.
- **Registry.** Layers rotate about the origin of the input cells. AA, AB, R and H
  stackings come from the input files and `moire shift`.
- **Angle.** The twist is an output. For "1.05 degrees", search with a window such as
  `--twist 1.0:1.1` and report which commensurate angle you chose.

Searches are fast at small angles too. Pass `--symmetric` (`symmetric=True`) only when the
cell must keep the common rotation axis of two hexagonal or two square layers. For large
strained searches set `--max-candidates`. For a monolayer or slab, pass `--surface` to `symmetry kpoints` and `kpath`.

### Before you hand over a structure

Report the twist, atom count, strain in each layer and the closest contact from
`summary`, and say that the structure is unrelaxed. Relay every warning. The task is
done when each file you name exists and its closest contact is physically reasonable.

[Conventions and handles](docs/conventions.md) defines every quantity. Read it before
you explain a number to someone. The [usage guide](USAGE_GUIDE.md) covers surfaces,
interfaces, adsorbates, defects and *k*-points.

## Changing it

```bash
python -m pip install -e ".[all]" pytest
python -m pytest tests -q -m "not slow"
python tools/check_docs.py
```

The full suite takes over ten minutes; run the files that match your change first. One
stress test marked `slow` can take twenty minutes by itself. It runs in CI, so leave it
out locally unless you changed `core/voids.py`.
`check_docs.py` runs every command in the documentation.

What the code does not tell you:

- **Bases.** `StructureRecord.lattice` holds lattice vectors as **rows**, like a
  POSCAR. The search engine in `moire/search/gram*.py` uses **columns**. The saved
  matrices are rows again.
- **Exactness.** Whether two bilayers are equivalent is decided with integers, and
  atoms are placed by coset enumeration. Keep floating-point comparisons out of both.
- **Tolerances and signs are results.** Changing one changes published structures.
  Treat it as a scientific change: compare candidate lists with
  `python benchmarks/benchmark_gram_search.py`, and record it in the changelog.
- **Output names.** Default file names go through `core/outputs.py`, which never
  overwrites an earlier run.
- **Dependencies.** NumPy is the only required one. Import the others inside the
  function that needs them.
- **New options** need `help=` text with units; a test enforces it.

The mathematics is proved in Lean; the program is not. Do not tell anyone that the code is
formally verified: say that the method's mathematics is, and point to
[Speed and verification](docs/verification.md).

[Architecture](docs/development/architecture.md) maps the packages, and
[algorithms](docs/technical/algorithms.md) links each method to its code. Read them
before moving code between modules.
