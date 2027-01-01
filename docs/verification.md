# Speed and verification

## How fast it is

One CELLSTINE search covers **every twist angle**. The angle is a result of the search,
so there is no range or step to choose, and no cell is lost between two steps. Of the
codes below, pymatgen also needs no angle, because it compares side lengths and areas.
The other five sweep the angle in steps.

### Compared with other codes

Every code was given the same question: list the commensurate cells of two layers with
moiré vectors up to a given length and a given strain *between* the layers (half of it in
each layer for CELLSTINE). The layers cover hexagonal, square, rectangular and oblique
lattices. Each entry is the time and, in brackets, the number of distinct cells found.
"Cells" counts all distinct cells found by any code.

<!-- table:start -->
| Layers, longest vector, strain | Cells | CELLSTINE | supercell-core | MLM | pymatgen | hetbuilder | Twister | CellMatch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Twisted graphene, 25 Å, no strain | 15 | 0.007 s (15) | 0.14 s (14) | 0.32 s (15) | 19 s (15) | 51 s (14) | 55 s (15) | > 600 s |
| Graphene / hBN, 20 Å, 2% | 41 | 0.009 s (41) | 0.14 s (11) | 4.2 s (25) | 30 s (41) | 48 s (15) | 37 s (23) | > 600 s |
| Graphene / MoS₂, 25 Å, 2% | 82 | 0.010 s (82) | 0.13 s (16) | 9.6 s (41) | 125 s (82) | 76 s (10) | 44 s (38) | > 600 s |
| FeSe / SrTiO₃(001), 25 Å, 4% | 57 | 0.008 s (57) | 0.20 s (12) | 4.4 s (35) | 6.3 s (57) | 22 s (10) | 26 s (29) | 382 s (57) |
| Graphene / FeSe, 25 Å, 2% | 28 | 0.009 s (28) | 0.093 s (5) | 2.9 s (3) | 82 s (28) | 19 s (3) | 23 s (3) | > 600 s |
| Graphene / black P, 25 Å, 2% | 58 | 0.007 s (58) | 0.18 s (8) | 4.5 s (2) | 113 s (58) | 38 s (5) | 29 s (2) | > 600 s |
| 1T′-WTe₂ / MoS₂, 25 Å, 2% | 2 | 0.009 s (2) | 0.13 s (0) | 1.1 s (0) | 6.3 s (2) | 23 s (2) | 13 s (0) | > 600 s |
| ReS₂ / graphene, 30 Å, 2% | 72 | 0.006 s (72) | 0.24 s (19) | 3.9 s (0) | 227 s (72) | 224 s (12) | 90 s (0) | > 600 s |
<!-- table:end -->

- **No code found a cell that CELLSTINE missed**, in any of these runs or in those of the
  figure below. pymatgen, which uses an unrelated method, found exactly the same cells
  whenever it finished. So did CellMatch.
- A low count is often a choice, not an error. supercell-core keeps the best cell at each
  angle. hetbuilder keeps one cell for each size at each angle. Twister keeps the smallest
  cells at each angle, for one chosen angle between the supercell vectors (here 60° for
  two hexagonal layers, otherwise 90°, as in its examples).
- [MLM](https://github.com/anikeya9/Multi-Layer-Moire-MLM-)
  ([arXiv:2605.05393](https://arxiv.org/abs/2605.05393)) is built for stacks of several
  layers, which this comparison does not test. At each angle it solves for the coordinates of
  every lattice vector in the other layer and keeps those close to integers. It then combines
  vectors with a chosen angle between them (here 60° or 120° for two hexagonal layers,
  otherwise 90°), so cells of other shapes are not found.
- supercell-core is a good choice if one low-strain cell per angle is enough.

### How the time grows with the cell size

![Time and number of cells found against the longest moiré vector, for the compared codes](images/scaling.png)

For twisted graphene CELLSTINE lists all 2,049 cells up to 300 Å in 0.40 s. supercell-core
takes 1.3 s there and returns 92 of them, because it keeps one cell per angle. MLM finds every
cell up to 100 Å, and needs 3.3 s at that size against 0.05 s.

For graphene on MoS₂ at 2% strain, the number of cells grows from 20 at 20 Å to 434,676 at
80 Å. CELLSTINE lists them all in 5.9 s. At 30 Å pymatgen needs 411 s for the same 278 cells
that CELLSTINE finds in 0.014 s, and at 40 Å it passes the 10-minute limit.

**Where supercell-core is faster.** Above about 50 Å, listing *every* strained cell takes
CELLSTINE longer than supercell-core needs for its one cell per angle: 5.9 s for 434,676 cells
against 0.30 s for 76 at 80 Å. Asking for a shortlist is the closer comparison. With
`--max-candidates 500`, CELLSTINE takes 0.20 s at 80 Å and returns the smallest cells and the
least strained ones at every size.

### Why it is fast

A code that sweeps the angle repeats its work at every step. supercell-core keeps that work
small: at each angle it scores single lattice vectors, not pairs, and keeps the best two.
Version 3.1.0 of CELLSTINE had no sweep, but it listed the supercells of each layer, and their
number grows as the fourth power of the length. Since 3.2.0 the search also works with single
vectors, without a sweep: each pair of equally long vectors fixes its own angle, and vectors
with the same angle form the cell. [The search note](../src/cellstine/moire/MOIRE_SEARCH.md#combining-matched-vectors)
explains why no cell is lost.

### How this was measured

- The programs are the published ones, called through their own interfaces: pymatgen
  2026.10.24 (`ZSLGenerator`), hetbuilder 0.6.75, supercell-core 0.1.7, MLM (`fastscan`, commit 166a418),
  [Twister](https://github.com/qtm-iisc/Twister) (`get_angle.py`, commit 474156a) and
  [CellMatch](https://data.mendeley.com/datasets/drx9wzhn75/1) (`match_cells.py`,
  AEYD_v1_0). Twister and CellMatch ran unchanged in the older Python versions they
  need. Twister reproduced the hBN/MoSe₂ result supplied with it. hetbuilder needed two standard
  C++ headers added at compile time.
- Codes that sweep used steps of 0.1° over the smallest range that contains every distinct
  twist. A finer step finds more cells and takes proportionally longer. CellMatch treats
  one angle per run, so it was run once per angle, and its time includes starting Python
  each time.
- MLM ran with the tolerance and the limit of 200 matches per angle that its own strained
  search uses, and with vectors along the lattice axes included. That limit is why it finds
  487, 530 and 530 graphene cells at 150, 200 and 300 Å. Without it, MLM found all 513 and
  908 cells at 150 and 200 Å and took longer. Its optional strain fit was not timed.
- CELLSTINE 3.2.0, supercell-core and MLM were run together for this release. The times of the
  other four codes are from the 3.1.0 comparison on the same computer.
- Each search used one processor core of an AMD Ryzen 5 4600H under Linux (WSL), and was
  stopped after 10 minutes. Several codes ran at once on separate cores, so differences of
  some tens of per cent are not significant.
- A separate check recomputes strain, twist and size from the integer supercell matrices of
  every code, and removes repeats of a smaller cell. The untwisted 1×1 cell of identical
  layers is not counted. Cells of the same size, strains and |twist| count once.
- Only the search is timed. It gives matrices; writing structures takes longer.

Run it with `python benchmarks/compare_codes.py`. The results are in
[`benchmarks/results/compare_codes.json`](../benchmarks/results/compare_codes.json).

### Compared with version 3.0.2

Both releases ran the same searches on one Windows computer (Python 3.14, NumPy 2.4).
Times include reading the layers and saving every cell. Both versions found the same
number of cells every time.

| Layers, longest vector, strain per layer | Lattices | Cells | 3.0.2 | 3.1.0 | Speed-up |
| --- | --- | ---: | ---: | ---: | ---: |
| Twisted graphene, 100 Å, none | hexagonal, equal | 229 | 6.8 s | 4.4 s | 1.5× |
| Graphene / MoS₂, 50 Å, 1% | hexagonal, different | 14,025 | 8.3 s | 1.9 s | 4.4× |
| FeSe / SrTiO₃(001), 60 Å, 2% | square / square | 44,248 | 25.2 s | 4.1 s | 6.2× |
| Graphene / FeSe, 45 Å, 1% | hexagonal / square | 2,934 | 1.7 s | 0.36 s | 4.8× |
| Graphene / black P, 40 Å, 1% | hexagonal / rectangular | 2,124 | 1.2 s | 0.27 s | 4.4× |
| 1T′-WTe₂ / MoS₂, 45 Å, 1% | rectangular / hexagonal | 1,960 | 1.0 s | 0.23 s | 4.3× |
| ReS₂ / graphene, 50 Å, 1% | oblique / hexagonal | 3,740 | 1.9 s | 0.38 s | 5.0× |

The gain is largest when many cells are saved, or when a twist range or atom limit is
given, because 3.1.0 applies these limits earlier.

### Compared with version 3.1.0

Measured the same way, on the same computer, with similar lattices. The number of cells is
the same in every case.

| Layers, longest vector, strain per layer | Cells | 3.1.0 | 3.2.0 | Speed-up |
| --- | ---: | ---: | ---: | ---: |
| Twisted graphene, 100 Å, none | 229 | 3.6 s | 0.085 s | 42× |
| Twisted graphene, 140 Å, 1.0° to 1.2°, none | 5 | 16 s | 0.12 s | 140× |
| Graphene / MoS₂, 50 Å, 1% | 14,025 | 1.0 s | 0.53 s | 1.9× |
| FeSe / SrTiO₃(001), 60 Å, 2% | 44,248 | 2.9 s | 1.6 s | 1.8× |
| Graphene / FeSe, 45 Å, 1% | 2,934 | 0.30 s | 0.15 s | 2.0× |
| Graphene / black P, 40 Å, 1% | 2,124 | 0.22 s | 0.12 s | 1.9× |
| ReS₂ / graphene, 50 Å, 1% | 3,740 | 0.31 s | 0.16 s | 1.9× |

For strained cells most of the time goes into describing and saving them, so the faster
search shows less in the total.

### Compared with brute force

The repository keeps a direct enumeration of all supercell pairs as an independent
check. For a graphene bilayer up to 16 Å it takes about 200 times longer than the search
and gives identical results. Run it with `python benchmarks/benchmark_gram_search.py`.

Times depend on the computer and its load. The cells found do not.

## Lean verification of the mathematics

The mathematics behind CELLSTINE has been written out and proved in
[Lean 4](https://lean-lang.org/) with its library Mathlib. Lean is a proof assistant: it
accepts a theorem only if every step follows from the rules of logic, so nothing rests on
a reader's judgement. The project has 62 files with 728 theorems and lemmas. None contains
an unproved step (`sorry` or `admit`), and none adds an axiom of its own. Most proofs were
developed with [Aristotle](https://aristotle.harmonic.fun/), a theorem-proving system by
Harmonic.

What is proved, in physical terms:

| Statement | Why it matters |
| --- | --- |
| Two supercells coincide after a rotation exactly when their metric (Gram) matrices are equal | The search can work without a trial angle |
| The matrix inequality used to accept a cell is equivalent to the limit on principal strain | No cell within the strain limits is rejected, and none outside is accepted |
| Both edges of a cell within the strain limits are matched vectors with nearly equal angles, and the search puts them in one group | Combining matched vectors loses no cell |
| If all matches of a group are integer combinations of two, their cell is the only primitive one | Most groups are settled without pairing vectors |
| A shortlist has the smallest cells and every best trade-off of size and strain | `--max-candidates` gives what the full list would |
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


The proofs are about the **mathematics**, in exact arithmetic. The program widens each limit
slightly to allow for rounding, which the proofs do not cover. They do not verify the
Python program, which uses floating-point numbers for lengths and angles, nor whether a
structure is physically sensible. The program is connected to them in three ways:

- tests check that the running code satisfies the proved statements, for example in
  `tests/test_moire_theory.py`;
- decisions that must be exact, such as whether two bilayers are the same, use integers;
- more than 4,000 automatic tests include the brute-force comparison above and the known
  twist angles of graphene and MoS₂.

The Lean files are in [`proofs/`](../proofs/README.md), with instructions for checking them
yourself. GitHub compiles them whenever they change. Source comments
name the theorem behind a step, for example `Cellstine.gram_eq_iff_exists_orthogonal`.
The [moiré search note](../src/cellstine/moire/MOIRE_SEARCH.md#mathematical-provenance)
lists the theorem for each step of the search.
