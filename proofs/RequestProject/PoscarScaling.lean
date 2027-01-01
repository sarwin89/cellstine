import Mathlib

/-!
# The POSCAR scaling factor

The second line of a POSCAR is VASP's scaling factor, and `io/native.py` reads
its three legal forms:

* a positive number, which multiplies the cell;
* a **negative** number, whose magnitude is the volume the cell is to have — the
  cell is then scaled by `(|s| / V)^(1/3)`;
* three numbers, which scale the three Cartesian components separately.

This file proves what the reader claims about them.

* `Cellstine.abs_det_volumeScale_smul` — a negative factor really does deliver
  the requested volume, exactly.
* `Cellstine.det_volumeScale_smul_pos_iff` — and it keeps the handedness of the
  cell, whereas reading the same number as a plain multiplier
  (`Cellstine.det_smul_neg_of_neg`) would turn a right-handed cell into a
  left-handed one and give it the wrong volume as well.
* `Cellstine.vecMul_scaled_cell` — a scaling factor is a linear map of space, so
  it moves Cartesian positions exactly as it moves the cell and leaves
  fractional coordinates alone.  That is why the reader multiplies Cartesian
  input by the factor and leaves direct input untouched.
* `Cellstine.wrap_sub_mem_lattice`, `Cellstine.wrap_mem_Ico` — wrapping the
  fractional coordinates into `[0, 1)` moves every atom by a whole lattice
  vector, so it never changes the structure.

## Main results

* `Cellstine.abs_det_volumeScale_smul`
* `Cellstine.det_volumeScale_smul_pos_iff`
* `Cellstine.vecMul_scaled_cell`
* `Cellstine.wrap_sub_mem_lattice`
-/

namespace Cellstine

open Matrix

/-! ### A negative factor is a target volume -/

/-- The factor `(|s| / V)^(1/3)` that a negative scaling factor stands for. -/
noncomputable def volumeScale (L : Matrix (Fin 3) (Fin 3) ℝ) (target : ℝ) : ℝ :=
  (target / |L.det|) ^ ((1 : ℝ) / 3)

theorem volumeScale_pos {L : Matrix (Fin 3) (Fin 3) ℝ} {target : ℝ} (ht : 0 < target)
    (hL : L.det ≠ 0) : 0 < volumeScale L target :=
  Real.rpow_pos_of_pos (div_pos ht (abs_pos.mpr hL)) _

theorem volumeScale_cube {L : Matrix (Fin 3) (Fin 3) ℝ} {target : ℝ} (ht : 0 < target)
    (hL : L.det ≠ 0) : volumeScale L target ^ 3 = target / |L.det| := by
  have hpos : 0 < target / |L.det| := div_pos ht (abs_pos.mpr hL)
  rw [volumeScale, ← Real.rpow_natCast (((target / |L.det|)) ^ ((1 : ℝ) / 3)) 3,
    ← Real.rpow_mul hpos.le]
  norm_num

/-- **A negative scaling factor delivers exactly the volume it names.** -/
theorem abs_det_volumeScale_smul {L : Matrix (Fin 3) (Fin 3) ℝ} {target : ℝ} (ht : 0 < target)
    (hL : L.det ≠ 0) : |((volumeScale L target) • L).det| = target := by
  have hs := volumeScale_pos ht hL
  have hcube := volumeScale_cube ht hL
  have hdet : ((volumeScale L target) • L).det = volumeScale L target ^ 3 * L.det := by
    simp
  rw [hdet, abs_mul, abs_of_pos (pow_pos hs 3), hcube]
  field_simp

/-- **And it keeps the handedness of the cell**, because the factor is
positive. -/
theorem det_volumeScale_smul_pos_iff {L : Matrix (Fin 3) (Fin 3) ℝ} {target : ℝ} (ht : 0 < target)
    (hL : L.det ≠ 0) : 0 < ((volumeScale L target) • L).det ↔ 0 < L.det := by
  have hs := volumeScale_pos ht hL
  have hdet : ((volumeScale L target) • L).det = volumeScale L target ^ 3 * L.det := by
    simp
  rw [hdet]
  exact mul_pos_iff_of_pos_left (pow_pos hs 3)

/-- **Reading the same number as a plain multiplier would turn the cell inside
out**: in three dimensions a negative multiplier flips the sign of the
determinant. -/
theorem det_smul_neg_of_neg {L : Matrix (Fin 3) (Fin 3) ℝ} {s : ℝ} (hs : s < 0)
    (hL : 0 < L.det) : (s • L).det < 0 := by
  have hdet : (s • L).det = s ^ 3 * L.det := by simp
  have : s ^ 3 < 0 := by
    have := mul_pos (mul_pos (neg_pos.mpr hs) (neg_pos.mpr hs)) (neg_pos.mpr hs)
    nlinarith
  rw [hdet]
  exact mul_neg_of_neg_of_pos this hL

/-! ### A scaling factor leaves fractional coordinates alone -/

/-- **Scaling is a map of space.**  If the cell is scaled by `D` and Cartesian
positions by the same `D`, the fractional coordinates are unchanged: an atom
with fractional coordinates `f` in the cell `L` still has them in `L D`. -/
theorem vecMul_scaled_cell {n : ℕ} (f : Fin n → ℝ) (L D : Matrix (Fin n) (Fin n) ℝ) :
    f ᵥ* (L * D) = (f ᵥ* L) ᵥ* D := (vecMul_vecMul f L D).symm

/-! ### Wrapping into the cell is a lattice translation -/

/-- The fractional coordinates wrapped into `[0, 1)`. -/
noncomputable def wrap {n : ℕ} (f : Fin n → ℝ) : Fin n → ℝ := fun i => Int.fract (f i)

theorem wrap_mem_Ico {n : ℕ} (f : Fin n → ℝ) (i : Fin n) :
    0 ≤ wrap f i ∧ wrap f i < 1 :=
  ⟨Int.fract_nonneg _, Int.fract_lt_one _⟩

/-- **Wrapping never changes the structure.**  The wrapped position differs from
the original by an integer vector, so in Cartesian terms by a lattice
translation. -/
theorem wrap_sub_mem_lattice {n : ℕ} (f : Fin n → ℝ) :
    ∃ k : Fin n → ℤ, ∀ i, f i - wrap f i = (k i : ℝ) :=
  ⟨fun i => ⌊f i⌋, fun i => by
    show f i - Int.fract (f i) = (⌊f i⌋ : ℝ)
    rw [Int.self_sub_fract]⟩

/-- In Cartesian terms: the wrapped atom sits on a lattice translate of the
original one. -/
theorem cartesian_wrap_sub {n : ℕ} (f : Fin n → ℝ) (L : Matrix (Fin n) (Fin n) ℝ) :
    ∃ k : Fin n → ℤ, f ᵥ* L - (wrap f) ᵥ* L = (fun i => (k i : ℝ)) ᵥ* L := by
  obtain ⟨k, hk⟩ := wrap_sub_mem_lattice f
  refine ⟨k, ?_⟩
  have hsub : f - wrap f = fun i => (k i : ℝ) := funext fun i => hk i
  rw [← Matrix.sub_vecMul, hsub]

end Cellstine
