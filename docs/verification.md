# Speed and verification

## How fast it is

Releases 3.0.2 and 3.1.0 were run on the same searches, on one Windows desktop with
Python 3.14 and NumPy 2.4. Times include reading the layers and saving every cell with
each version's default settings. Both versions found the same number of cells every time.

| Search | Cells | 3.0.2 | 3.1.0 | Speed-up |
| --- | ---: | ---: | ---: | ---: |
| Graphene on MoS₂, 60 Å, 1% per layer | 58,544 | 50.9 s | 10.5 s | 4.9× |
| The same, twist 9° to 14° only | 10,178 | 17.8 s | 2.8 s | 6.3× |
| Graphene bilayer, 200 Å, up to 2,000 atoms | 70 | 13.1 s | 2.6 s | 5.0× |
| Graphene bilayer, 100 Å, no strain | 230 | 7.5 s | 4.9 s | 1.5× |
| MoS₂ bilayer, 80 Å, no strain | 180 | 2.0 s | 1.4 s | 1.5× |

The gain is largest when many cells are saved, or when a twist range or atom limit is
given, because 3.1.0 applies these limits earlier.

Two other comparisons give a sense of scale:

- **Against brute force.** The repository keeps a direct enumeration of all supercell
  pairs as an independent check. For a graphene bilayer up to 16 Å it takes about 5.6 s
  and the search 0.03 s, roughly 200 times less, with identical results. The ratio grows
  with the cell length. Run it with `python benchmarks/benchmark_gram_search.py`.
- **Near the magic angle.** `--symmetric` finds the graphene cells between 1.0° and 1.2°
  in about 0.1 to 0.2 s. The general search takes about 30 s and finds the same cells.

Times depend on the computer and its load. The cells found do not.

## Lean verification of the mathematics

The mathematics behind CELLSTINE has been written out and proved in
[Lean 4](https://lean-lang.org/) with its library Mathlib. Lean is a proof assistant: it
accepts a theorem only if every step follows from the rules of logic, so nothing rests on
a reader's judgement. The project has 58 files with 677 theorems and lemmas. None contains
an unproved step (`sorry` or `admit`), and none adds an axiom of its own. The proofs were
developed with [Aristotle](https://aristotle.harmonic.fun/), a theorem-proving system by
Harmonic.

What is proved, in physical terms:

| Statement | Why it matters |
| --- | --- |
| Two supercells coincide after a rotation exactly when their metric (Gram) matrices are equal | The search can work without a trial angle |
| The matrix inequality used to join the layers is equivalent to the limit on principal strain | No cell within the strain limits is rejected, and none outside is accepted |
| The twist angle exists and is unique modulo 360° | Each cell has one well-defined angle |
| The strain sharing used is the optimal one for the two limits | Neither layer is strained more than necessary |
| Two cells get the same integer label exactly when they are the same bilayer in another basis | Duplicates are removed, and different structures are kept |
| `--symmetric` lists every cell with the common rotation axis | The fast search misses none of them |
| The supercell is filled with each atom exactly once | No missing or doubled atoms |
| The search for nearest periodic images is complete, and rounding fractional coordinates is not | Contact distances are right in skewed cells |

Further proofs cover the commensurate angles of twisted hexagonal bilayers, surface cells
and stacking, *k*-meshes and the Brillouin zone, defect–image distances, and the
equivalence of defect sites.

### What this does and does not guarantee

The proofs are about the **mathematics**, in exact arithmetic. They do not verify the
Python program, which uses floating-point numbers for lengths and angles, nor whether a
structure is physically sensible. The program is connected to them in three ways:

- tests check that the running code satisfies the proved statements, for example in
  `tests/test_moire_theory.py`;
- decisions that must be exact, such as whether two bilayers are the same, use integers;
- more than 4,000 automatic tests include the brute-force comparison above and the known
  twist angles of graphene and MoS₂.

The Lean files are kept separately and are not part of this repository. Source comments
name the theorem behind a step, for example `Cellstine.gram_eq_iff_exists_orthogonal`.
The [moiré search note](../src/cellstine/moire/MOIRE_SEARCH.md#mathematical-provenance)
lists the theorem for each step of the search.
