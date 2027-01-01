import Mathlib

/-!
# What a shift on a `KPOINTS` line does to the sampling mesh

`symmetry kpoints` can write its Brillouin-zone mesh as VASP's *automatic* four
lines: a mode word, the three divisions, and a shift.  Along one axis the mesh
is then

```text
k i = (i + s) / n,   i = 0, …, n - 1
```

with the shift `s` measured **in grid steps**, and the mode word `Monkhorst`
already contributing `s = 1/2` on every axis whose division `n` is even.  The
question this file settles is what happens when the same half step is written
twice — once in the mode word and once on the shift line — which is the mistake
`io/kpoints.py` used to make and now cannot.

Doubling the half step is a whole grid step, and a whole grid step is just a
relabelling of the index: it maps the mesh onto itself.  So `Monkhorst` plus a
shift of `1/2` is not the half-shifted mesh at all, it is the Γ-centred mesh.

Mesh points are compared modulo one reciprocal lattice vector, and every point
of every mesh in play is a multiple of `1 / (2 n)`, so the mesh of one axis is
recorded here as the finite set of numerators over the common denominator `2 n`,
living in `ZMod (2 n)`: `Cellstine.axisMesh n d` is the mesh whose shift is
`d / 2` grid steps, so `d = 0` is Γ-centred and `d = 1` is half shifted.

## Main results

* `Cellstine.axisMesh_add_two` — shifting by a whole grid step leaves the mesh
  unchanged, and `Cellstine.axisMesh_two` — in particular the twice-written half
  step gives back the Γ-centred mesh.
* `Cellstine.axisMesh_one_ne_axisMesh_zero` — the half-shifted mesh really is a
  different mesh, since it misses Γ (`Cellstine.zero_notMem_axisMesh_one`), so
  the wrong spelling loses the mesh that was asked for.
* `Cellstine.axisMeshPoint_whole_step` — the same fact for the real mesh points: a
  whole extra step turns point `i` into point `i + 1`.
-/

namespace Cellstine

/-- Point `i` of an `n`-division axis carrying a shift of `s` grid steps. -/
noncomputable def axisMeshPoint (n : ℕ) (s : ℝ) (i : ℤ) : ℝ := ((i : ℝ) + s) / (n : ℝ)

/-- A whole extra grid step relabels the mesh: point `i` becomes point `i + 1`. -/
theorem axisMeshPoint_whole_step (n : ℕ) (s : ℝ) (i : ℤ) :
    axisMeshPoint n (s + 1) i = axisMeshPoint n s (i + 1) := by
  unfold axisMeshPoint
  push_cast
  ring

/-- The mesh of one axis with `n` divisions and a shift of `d / 2` grid steps,
recorded as the numerators of its points over the common denominator `2 n`.
Points are compared modulo a reciprocal lattice vector, which is why the
numerators live in `ZMod (2 n)`. -/
def axisMesh (n : ℕ) (d : ℤ) : Finset (ZMod (2 * n)) :=
  (Finset.range n).image fun i : ℕ => ((2 * (i : ℤ) + d : ℤ) : ZMod (2 * n))

theorem mem_axisMesh {n : ℕ} {d : ℤ} {x : ZMod (2 * n)} :
    x ∈ axisMesh n d ↔ ∃ i < n, x = ((2 * (i : ℤ) + d : ℤ) : ZMod (2 * n)) := by
  simp [axisMesh, eq_comm]

/-- The numerator `2 n` is a whole reciprocal lattice vector, so it vanishes. -/
private theorem cast_two_mul_self (n : ℕ) : ((2 * (n : ℤ) : ℤ) : ZMod (2 * n)) = 0 := by
  have : ((2 * (n : ℤ) : ℤ) : ZMod (2 * n)) = (((2 * n : ℕ) : ℤ) : ZMod (2 * n)) := by
    push_cast
    ring
  rw [this, Int.cast_natCast, ZMod.natCast_self]

/-- Shifting the mesh by a whole grid step maps it onto itself. -/
theorem axisMesh_add_two (n : ℕ) (d : ℤ) : axisMesh n (d + 2) = axisMesh n d := by
  ext x
  simp only [mem_axisMesh]
  constructor
  · rintro ⟨i, hi, rfl⟩
    rcases eq_or_lt_of_le (Nat.succ_le_of_lt hi) with h | h
    · refine ⟨0, Nat.pos_of_ne_zero (by omega), ?_⟩
      have hn : ((i : ℤ) + 1) = (n : ℤ) := by exact_mod_cast h
      have hrw : (2 * (i : ℤ) + (d + 2)) = 2 * (n : ℤ) + (2 * ((0 : ℕ) : ℤ) + d) := by
        rw [← hn]; push_cast; ring
      rw [hrw]
      push_cast [cast_two_mul_self n]
      ring
    · refine ⟨i + 1, h, ?_⟩
      push_cast
      ring
  · rintro ⟨i, hi, rfl⟩
    rcases Nat.eq_zero_or_pos i with rfl | hpos
    · have hn : 0 < n := hi
      refine ⟨n - 1, Nat.sub_lt hn Nat.one_pos, ?_⟩
      have hcast : ((n - 1 : ℕ) : ℤ) = (n : ℤ) - 1 := by omega
      have : (2 * ((n - 1 : ℕ) : ℤ) + (d + 2)) = 2 * (n : ℤ) + (2 * ((0 : ℕ) : ℤ) + d) := by
        rw [hcast]; push_cast; ring
      rw [this]
      push_cast [cast_two_mul_self n]
      ring
    · refine ⟨i - 1, (Nat.sub_le i 1).trans_lt hi, ?_⟩
      have hcast : ((i - 1 : ℕ) : ℤ) = (i : ℤ) - 1 := by omega
      rw [hcast]
      push_cast
      ring_nf

/-- Writing the half step twice — once in the word `Monkhorst`, once on the shift
line — gives back the Γ-centred mesh, not the half-shifted one. -/
theorem axisMesh_two (n : ℕ) : axisMesh n 2 = axisMesh n 0 := by
  simpa using axisMesh_add_two n 0

/-- The half-shifted mesh does not contain Γ. -/
theorem zero_notMem_axisMesh_one (n : ℕ) : (0 : ZMod (2 * n)) ∉ axisMesh n 1 := by
  rw [mem_axisMesh]
  rintro ⟨i, -, hx⟩
  have hzero : ((2 * (i : ℤ) + 1 : ℤ) : ZMod (2 * n)) = 0 := hx.symm
  have hdvd : ((2 * n : ℕ) : ℤ) ∣ (2 * (i : ℤ) + 1) := by
    have := (ZMod.intCast_zmod_eq_zero_iff_dvd (2 * (i : ℤ) + 1) (2 * n)).mp (by
      simpa using hzero)
    exact_mod_cast this
  have h2 : (2 : ℤ) ∣ (2 * (i : ℤ) + 1) := dvd_trans (by push_cast; exact ⟨(n : ℤ), rfl⟩) hdvd
  omega

/-- Γ-centred and half-shifted are genuinely different meshes. -/
theorem axisMesh_one_ne_axisMesh_zero (n : ℕ) (hn : 0 < n) : axisMesh n 1 ≠ axisMesh n 0 := by
  intro h
  have hmem : (0 : ZMod (2 * n)) ∈ axisMesh n 0 := by
    rw [mem_axisMesh]
    exact ⟨0, hn, by push_cast; ring⟩
  exact zero_notMem_axisMesh_one n (h ▸ hmem)

end Cellstine
