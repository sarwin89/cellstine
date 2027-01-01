# Lean proofs

These files prove the mathematics behind CELLSTINE in [Lean 4](https://lean-lang.org/)
with its library Mathlib: 62 files with 728 theorems and lemmas, no unproved step, and no
axiom beyond those Lean and Mathlib use. They were developed with
[Aristotle](https://aristotle.harmonic.fun/) by Harmonic, except the four files on the
search of version 3.2.0 (`MatchAngle`, `LoneLattice`, `MatchSelection`, `MatchSearch`), which
were written with [Claude Code](https://claude.com/claude-code).

CELLSTINE does not need them to run. They are here so that you can read and check them.

## Check them yourself

Install Lean with [elan](https://github.com/leanprover/elan), then run in this folder:

```bash
lake exe cache get
lake build
```

The first command downloads a compiled Mathlib, which takes several gigabytes. `lake build`
ends without an error when Lean accepts every proof. The
[Lean proofs workflow](../.github/workflows/lean.yml) does the same on GitHub.

## Where to start

- [`Main.lean`](RequestProject/Main.lean) imports every file.
- [`MatchSearch.lean`](RequestProject/MatchSearch.lean) proves that the current bilayer search
  loses no cell.
- The [moiré search note](../src/cellstine/moire/MOIRE_SEARCH.md#mathematical-provenance)
  lists the theorem behind each step of the search.
- [Speed and verification](../docs/verification.md#lean-verification-of-the-mathematics)
  explains the results in physical terms, and what they do not cover: the proofs concern
  exact mathematics, not the Python program.

## Credit

The [credit terms](../NOTICE) of CELLSTINE, by Sarwin Chandran, apply here too.
