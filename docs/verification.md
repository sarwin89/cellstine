# Speed and verification

## How fast it is

One CELLSTINE search covers **every twist angle**. The angle is a result of the search,
so there is no range or step to choose, and no cell is lost between two steps. Of the
codes below, pymatgen also needs no angle, because it compares side lengths and areas.
The other four sweep the angle in steps.

### Compared with other codes

Every code was given the same question: list the commensurate cells of two layers with
moiré vectors up to a given length and a given strain *between* the layers (half of it in
each layer for CELLSTINE). The layers cover hexagonal, square, rectangular and oblique
lattices. Each entry is the time and, in brackets, the number of distinct cells found.
"Cells" counts all distinct cells found by any code.

<!-- table:start -->
| Layers, longest vector, strain | Cells | CELLSTINE | pymatgen | hetbuilder | supercell-core | Twister | CellMatch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Twisted graphene, 25 Å, no strain | 15 | 0.021 s (15) | 19 s (15) | 51 s (14) | 0.25 s (14) | 55 s (15) | > 600 s |
| Graphene / hBN, 20 Å, 2% | 41 | 0.027 s (41) | 30 s (41) | 48 s (15) | 0.25 s (11) | 37 s (23) | > 600 s |
| Graphene / MoS₂, 25 Å, 2% | 82 | 0.025 s (82) | 125 s (82) | 76 s (10) | 0.16 s (16) | 44 s (38) | > 600 s |
| FeSe / SrTiO₃(001), 25 Å, 4% | 57 | 0.011 s (57) | 6.3 s (57) | 22 s (10) | 0.20 s (12) | 26 s (29) | 382 s (57) |
| Graphene / FeSe, 25 Å, 2% | 28 | 0.017 s (28) | 82 s (28) | 19 s (3) | 0.097 s (5) | 23 s (3) | > 600 s |
| Graphene / black P, 25 Å, 2% | 58 | 0.013 s (58) | 113 s (58) | 38 s (5) | 0.21 s (8) | 29 s (2) | > 600 s |
| 1T′-WTe₂ / MoS₂, 25 Å, 2% | 2 | 0.013 s (2) | 6.3 s (2) | 23 s (2) | 0.14 s (0) | 13 s (0) | > 600 s |
| ReS₂ / graphene, 30 Å, 2% | 72 | 0.013 s (72) | 227 s (72) | 224 s (12) | 0.29 s (19) | 90 s (0) | > 600 s |
<!-- table:end -->

- **No code found a cell that CELLSTINE missed**, in any of these runs or in those of the
  figure below. pymatgen, which uses an unrelated method, found exactly the same cells
  whenever it finished. So did CellMatch.
- A low count is often a choice, not an error. supercell-core keeps the best cell at each
  angle. hetbuilder keeps one cell for each size at each angle. Twister keeps the smallest
  cells at each angle, for one chosen angle between the supercell vectors (here 60° for
  two hexagonal layers, otherwise 90°, as in its examples).
- supercell-core is a good choice if one low-strain cell per angle is enough.

### How the time grows with the cell size

![Time and number of cells found against the longest moiré vector, for six codes](images/scaling.png)

For graphene on MoS₂ at 2% strain, the number of cells grows from 20 at 20 Å to 434,676 at
80 Å. CELLSTINE lists them all in 26 s. At 30 Å pymatgen needs 411 s for the same 278 cells
that CELLSTINE finds in 0.03 s, and at 40 Å it passes the 10-minute limit.

supercell-core stays fast at every size, and above about 50 Å it is faster than the general
CELLSTINE search. The number of cells it returns is limited by the number of angles: 76 of the
434,676. For twisted graphene, `--symmetric` is faster still and complete: all 2,049 cells
up to 300 Å in 0.23 s.

The general search also needs more memory as cells grow. For twisted graphene at 200 Å it
needed more than 1.5 GB, and we did not complete that run. Use `--symmetric` there.

### How this was measured

- The programs are the published ones, called through their own interfaces: pymatgen
  2026.10.24 (`ZSLGenerator`), hetbuilder 0.6.75, supercell-core 0.1.7,
  [Twister](https://github.com/qtm-iisc/Twister) (`get_angle.py`, commit 474156a) and
  [CellMatch](https://data.mendeley.com/datasets/drx9wzhn75/1) (`match_cells.py`,
  AEYD_v1_0). Twister and CellMatch ran unchanged in the older Python versions they
  need. Twister reproduced the hBN/MoSe₂ result supplied with it. hetbuilder needed two standard
  C++ headers added at compile time.
- Codes that sweep used steps of 0.1° over the smallest range that contains every distinct
  twist. A finer step finds more cells and takes proportionally longer. CellMatch treats
  one angle per run, so it was run once per angle, and its time includes starting Python
  each time.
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

### Compared with brute force

The repository keeps a direct enumeration of all supercell pairs as an independent
check. For a graphene bilayer up to 16 Å it takes about 200 times longer than the search
and gives identical results. Run it with `python benchmarks/benchmark_gram_search.py`.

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

The Lean files are in [`proofs/`](../proofs/README.md), with instructions for checking them
yourself. GitHub compiles them whenever they change. Source comments
name the theorem behind a step, for example `Cellstine.gram_eq_iff_exists_orthogonal`.
The [moiré search note](../src/cellstine/moire/MOIRE_SEARCH.md#mathematical-provenance)
lists the theorem for each step of the search.
