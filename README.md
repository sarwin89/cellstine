# CELLSTINE

**Commensurate moiré cells, surfaces, interfaces, adsorbates and point defects for first-principles calculations.**

[![Version 3.2.0](https://img.shields.io/badge/version-3.2.0-informational)](https://github.com/sarwin89/cellstine/blob/main/CHANGELOG.md)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](#installation)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/sarwin89/cellstine/blob/main/LICENSE)

CELLSTINE (CELL Superlattice Transformation INterface and Engine) turns the
POSCARs of your materials into the periodic cells you need for VASP and other
plane-wave or tight-binding codes. Use it from the command line, through
guided questions, or from Python. The only required dependency is NumPy.

![Twisted bilayer graphene at 3.15 degrees, built with CELLSTINE](https://raw.githubusercontent.com/sarwin89/cellstine/main/docs/images/twisted-bilayer-graphene.png)

## What it does

| You want | Command |
| --- | --- |
| A commensurate cell of two twisted or lattice-mismatched layers | `cellstine moire search`, then `moire build` |
| A slab cut from a bulk crystal, with its adsorption sites | `cellstine surface build`, `surface sites` |
| A strain-matched interface between two crystals | `cellstine interface match`, then `interface build` |
| A molecule on a surface at a chosen site and height | `cellstine adsorbate place` |
| Vacancies, substitutions, interstitials and adatoms, one per inequivalent site | `cellstine defect analyse`, then `defect generate` |
| A start for a nudged-elastic-band run | `cellstine defect path`, `adsorbate path` |
| Space group, primitive cell, *k*-mesh or band path | `cellstine symmetry analyse`, `reduce`, `kpoints`, `kpath` |

In a moiré search **the twist angle is an output**. You give the longest
moiré vector you can afford and the strain you will accept, and CELLSTINE lists
every commensurate cell within those limits with its angle, size and strain. No
angle grid is scanned, so no commensurate angle falls between grid points.

## Installation

```bash
python -m pip install "cellstine[all] @ git+https://github.com/sarwin89/cellstine.git"
```

`[all]` adds spglib (space groups), Matplotlib and Plotly (figures), pymatgen
(other file formats) and Rich (nicer prompts). Leave it out for a NumPy-only
install. To work on the source instead, clone the repository and run
`python -m pip install -e ".[all]"`.

## A first example: twisted bilayer graphene

The example structures are in
[`input/examples`](https://github.com/sarwin89/cellstine/tree/main/input/examples).
`--rigid` allows no strain, so only the exact commensurate angles appear:

```bash
cellstine moire search input/examples/graph.vasp input/examples/graph.vasp --length 20 --rigid
```

```text
 idx  twist (deg)    a (Ang)    b (Ang)  gamma (deg)    atoms: top + bottom = total    mismatch e1, e2 (%)   top (%)  bottom (%)
   1*      0.0000      2.455      2.455       120.00             2 +      2 =     4      +0.000,   +0.000    +0.000      +0.000
   2      21.7868      6.496      6.496       120.00            14 +     14 =    28      +0.000,   +0.000    +0.000      +0.000
   3      27.7958      8.853      8.853       120.00            26 +     26 =    52      +0.000,   +0.000    +0.000      +0.000
   4      13.1736     10.703     10.703       120.00            38 +     38 =    76      +0.000,   +0.000    +0.000      +0.000
```

Write the 21.79° cell (idx 2) as a POSCAR, using the run folder the search printed:

```bash
cellstine moire build runs/moire/<run-id>/manifest.json --indexes 2 --interlayer-distance 3.35 --vacuum 15
```

Small angles need longer cells. This lists the five cells between 1.0° and 1.2°,
including the 11,164-atom cell at 1.08°, in under a second of search time:

```bash
cellstine moire search input/examples/graph.vasp input/examples/graph.vasp --length 140 --rigid --twist 1.0:1.2
```

Two different layers need some strain. Here each layer may be strained by up to 1%:

```bash
cellstine moire search input/examples/graph.vasp input/examples/mos2.vasp --length 30 --strain 0.01
```

Running `cellstine` on its own starts guided mode, which asks for each input
and shows the equivalent command before it runs anything.

## The handles that matter most

| Handle | Meaning |
| --- | --- |
| `--length L` | longest moiré lattice vector, in Å; the main control of cell size |
| `--strain e` | largest principal strain in **each** layer, as a fraction (0.01 = 1%), so two layers can absorb a mismatch of about 2e |
| `--rigid` | no strain; use it for twisted homobilayers |
| `--top-strain`, `--bottom-strain` | separate limits; `--bottom-strain 0` keeps a substrate unstrained |
| `--twist 1.0:1.2` | list only this range of angles, in degrees |
| `--atoms N` | largest number of atoms in the cell |
| `--symmetric` | keep only cells with the 3/6-fold or 4-fold rotation of the layers |
| `--interlayer-distance d` | gap from the highest atom of the bottom layer to the lowest atom of the top layer, in Å |

A positive twist turns the top layer counter-clockwise relative to the bottom
one. Units, signs, stacking registry, strain sharing and the *k*-space
convention are all in
[Conventions and handles](https://github.com/sarwin89/cellstine/blob/main/docs/conventions.md).
`cellstine moire search --help`, or `--help` on any other command, explains
every option.

## Fast, and checked

- One search covers **every twist angle**. There is no angle range or step to choose.
- For graphene on MoS₂ up to 30 Å, at 1% strain per layer, it lists all 278 distinct cells
  in 0.014 s. pymatgen finds the same 278 in about 7 minutes. Twister finds 65 of them in
  82 s, and CellMatch does not finish in 10 minutes.
- In tests on eight different bilayers, no other code found a cell that CELLSTINE missed.
- For twisted graphene it is faster than every other code tested, at every size up to 300 Å,
  and finds all 2,049 cells. For very many strained cells, ask for a shortlist with
  `--max-candidates`.
- Compared with 3.1.0, twisted graphene up to 100 Å runs 42 times faster and strained layers
  about twice as fast, with the same number of cells.
- The mathematics of the method is **machine-checked in Lean 4**: 728 theorems and lemmas,
  including that the strain test is exact and that no equivalent bilayers are confused.
- The Python code is tested against those statements, against a brute-force search and
  against the known angles of twisted graphene and MoS₂.

[Speed and verification](https://github.com/sarwin89/cellstine/blob/main/docs/verification.md)
has the measurements, what is proved and what the proofs do not cover.

## What to check before you compute

- The structures are **unrelaxed**. Interlayer distances, adsorption heights and
  the strain sharing are starting points, not predictions.
- CELLSTINE reports the closest interatomic contact and warns when atoms are
  too close. Look at the structure too: `cellstine view POSCAR`.
- Multi-layer stacks (`moire stack-search`, `moire stack-build`) are
  experimental, and their file format may change.
- Surface cells of strongly skewed bulk cells may not be the smallest possible.
  Start from the conventional cell:
  `cellstine symmetry reduce POSCAR --cell conventional`.

## Documentation

- [Tutorial](https://github.com/sarwin89/cellstine/blob/main/docs/quickstart.md): each workflow, start to finish
- [Conventions and handles](https://github.com/sarwin89/cellstine/blob/main/docs/conventions.md)
- [Guide as a PDF](https://github.com/sarwin89/cellstine/blob/main/docs/CELLSTINE-guide.pdf)
- [Usage guide](https://github.com/sarwin89/cellstine/blob/main/USAGE_GUIDE.md): all workflows in detail, and the Python interface
- [Documentation index](https://github.com/sarwin89/cellstine/blob/main/docs/README.md)
- [AGENTS.md](https://github.com/sarwin89/cellstine/blob/main/AGENTS.md): for AI coding assistants
- [Changelog](https://github.com/sarwin89/cellstine/blob/main/CHANGELOG.md)

## Credit and citation

- **In papers and reports**, cite CELLSTINE using
  [CITATION.cff](https://github.com/sarwin89/cellstine/blob/main/CITATION.cff)
  and state the version (`cellstine --version`).
- **If you reuse the code**, the MIT License requires you to keep its copyright
  notice.
- **If you build on the design or algorithms**, especially the core architecture,
  credit Sarwin Chandran as well.
  [NOTICE](https://github.com/sarwin89/cellstine/blob/main/NOTICE)
  explains this and gives a line you can copy. It applies equally when an AI
  assistant does the work.

## Reporting problems

Report problems on the
[issue tracker](https://github.com/sarwin89/cellstine/issues), and attach the
`manifest.json` of the run: it records the inputs and every parameter.

Written by Sarwin Chandran. Released under the
[MIT License](https://github.com/sarwin89/cellstine/blob/main/LICENSE).
