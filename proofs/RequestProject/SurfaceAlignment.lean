import Mathlib
import RequestProject.ViewFrame

/-!
# Putting the surface plane in the `xy` plane

Every slab stage wants the same convention: `a` along `+x`, `b` in the `xy`
plane, heights along Cartesian `z`.  `io/orientation.py` reaches it by building
the frame

```text
x̂ = a / ‖a‖,   ẑ = (a × b) / ‖a × b‖,   ŷ = ẑ × x̂
```

re-expressing every position in it, and then *setting* the two out-of-plane
components of `a` and the `z` component of `b` to zero.  That last step is only
a numerical clean-up if those components are exactly zero to begin with.

This file proves they are, and that the change of frame is a rigid rotation.

* `Cellstine.alignFrame_mul_transpose`, `Cellstine.alignFrame_det_eq_one` — the
  frame is orthonormal and right-handed, so it is a rotation, not a reflection.
* `Cellstine.alignFrame_preserves_dist_sq` — no interatomic distance changes.
* `Cellstine.alignFrame_apply_first` — `a` really does land on `(‖a‖, 0, 0)`.
* `Cellstine.alignFrame_apply_second_height`,
  `Cellstine.alignFrame_apply_second_pos` — `b` really does land in the plane,
  on the `+y` side: its `z` component is zero and its `y` component is
  `‖a × b‖ / ‖a‖`, the width of the surface cell.
* `Cellstine.alignFrame_height` — the new `z` of any position is its height
  above the surface plane, and it is positive for `c` exactly when the cell is
  right-handed.

## Main results

* `Cellstine.alignFrame_apply_first`
* `Cellstine.alignFrame_apply_second_height`, `Cellstine.alignFrame_apply_second_pos`
* `Cellstine.alignFrame_height`
-/

namespace Cellstine

open Matrix

/-! ### Cross-product identities -/

theorem cross_dotProduct_left (a b : Fin 3 → ℝ) : crossProduct a b ⬝ᵥ a = 0 := by
  simp [crossProduct, dotProduct, Fin.sum_univ_three]; ring

theorem cross_dotProduct_right (a b : Fin 3 → ℝ) : crossProduct a b ⬝ᵥ b = 0 := by
  simp [crossProduct, dotProduct, Fin.sum_univ_three]; ring

theorem cross_cross_dotProduct_left (a b : Fin 3 → ℝ) :
    crossProduct (crossProduct a b) a ⬝ᵥ a = 0 := by
  simp [crossProduct, dotProduct, Fin.sum_univ_three]; ring

theorem cross_cross_dotProduct_right (a b : Fin 3 → ℝ) :
    crossProduct (crossProduct a b) a ⬝ᵥ b = crossProduct a b ⬝ᵥ crossProduct a b := by
  simp [crossProduct, dotProduct, Fin.sum_univ_three]; ring

/-! ### The alignment frame -/

/-- A vector divided by its length. -/
noncomputable def unitVec (w : Fin 3 → ℝ) : Fin 3 → ℝ := (Real.sqrt (w ⬝ᵥ w))⁻¹ • w

theorem dotProduct_self_nonneg (w : Fin 3 → ℝ) : 0 ≤ w ⬝ᵥ w :=
  Finset.sum_nonneg fun i _ => mul_self_nonneg (w i)

theorem sqrt_dotProduct_pos {w : Fin 3 → ℝ} (hw : w ≠ 0) : 0 < Real.sqrt (w ⬝ᵥ w) := by
  refine Real.sqrt_pos.mpr (lt_of_le_of_ne (dotProduct_self_nonneg w) ?_)
  exact Ne.symm ((dotProduct_self_eq_zero (v := w)).not.mpr hw)

/-- The frame `io/orientation.py` builds from the two in-plane vectors, as rows
`(x̂, ŷ, ẑ)`: a position is re-expressed by multiplying it on the left. -/
noncomputable def alignFrame (a b : Fin 3 → ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  viewFrame (unitVec a) (unitVec (crossProduct a b))

variable {a b : Fin 3 → ℝ}

theorem unitVec_dotProduct_self (hw : a ≠ 0) : unitVec a ⬝ᵥ unitVec a = 1 :=
  normalise_dotProduct_self a hw

theorem normal_dotProduct_first (a b : Fin 3 → ℝ) :
    unitVec (crossProduct a b) ⬝ᵥ unitVec a = 0 := by
  simp [unitVec, smul_dotProduct, dotProduct_smul, cross_dotProduct_left]

/-- The frame is orthonormal. -/
theorem alignFrame_mul_transpose (ha : a ≠ 0) (hab : crossProduct a b ≠ 0) :
    alignFrame a b * (alignFrame a b)ᵀ = 1 :=
  viewFrame_mul_transpose _ _ (unitVec_dotProduct_self ha) (unitVec_dotProduct_self hab)
    (normal_dotProduct_first a b)

/-- The frame is right-handed: aligning a slab does not turn it into its mirror
image. -/
theorem alignFrame_det_eq_one (ha : a ≠ 0) (hab : crossProduct a b ≠ 0) :
    (alignFrame a b).det = 1 :=
  viewFrame_det_eq_one _ _ (unitVec_dotProduct_self ha) (unitVec_dotProduct_self hab)
    (normal_dotProduct_first a b)

/-- No interatomic distance changes. -/
theorem alignFrame_preserves_dist_sq (ha : a ≠ 0) (hab : crossProduct a b ≠ 0)
    (x y : Fin 3 → ℝ) :
    (alignFrame a b *ᵥ x - alignFrame a b *ᵥ y) ⬝ᵥ (alignFrame a b *ᵥ x - alignFrame a b *ᵥ y)
      = (x - y) ⬝ᵥ (x - y) :=
  viewFrame_preserves_dist_sq _ _ (unitVec_dotProduct_self ha) (unitVec_dotProduct_self hab)
    (normal_dotProduct_first a b) x y

/-! ### Where the cell vectors land -/

/-- **`a` lands on the `x` axis.**  Both of its other components are exactly
zero, so zeroing them is a clean-up and not a correction. -/
theorem alignFrame_apply_first (ha : a ≠ 0) :
    alignFrame a b *ᵥ a = ![Real.sqrt (a ⬝ᵥ a), 0, 0] := by
  have hnn : (0:ℝ) ≤ a ⬝ᵥ a := dotProduct_self_nonneg a
  have hsq : a ⬝ᵥ a = Real.sqrt (a ⬝ᵥ a) ^ 2 := (Real.sq_sqrt hnn).symm
  have hpos : 0 < Real.sqrt (a ⬝ᵥ a) := sqrt_dotProduct_pos ha
  have h0 : (alignFrame a b *ᵥ a) 0 = Real.sqrt (a ⬝ᵥ a) := by
    show unitVec a ⬝ᵥ a = _
    rw [unitVec, smul_dotProduct, smul_eq_mul]
    set s := Real.sqrt (a ⬝ᵥ a)
    rw [hsq]
    field_simp
  have h1 : (alignFrame a b *ᵥ a) 1 = 0 := by
    simp [alignFrame, viewFrame, Matrix.mulVec, dotProduct, crossProduct, unitVec,
      Fin.sum_univ_three, Matrix.of_apply]
    ring_nf
  have h2 : (alignFrame a b *ᵥ a) 2 = 0 := by
    show unitVec (crossProduct a b) ⬝ᵥ a = 0
    rw [unitVec, smul_dotProduct, smul_eq_mul, cross_dotProduct_left, mul_zero]
  funext i
  fin_cases i
  · simpa using h0
  · simpa using h1
  · simpa using h2

/-- **`b` lands in the plane.**  Its `z` component is exactly zero. -/
theorem alignFrame_apply_second_height (a b : Fin 3 → ℝ) :
    (alignFrame a b *ᵥ b) 2 = 0 := by
  show unitVec (crossProduct a b) ⬝ᵥ b = 0
  rw [unitVec, smul_dotProduct, smul_eq_mul, cross_dotProduct_right, mul_zero]

/-- And its `y` component is the width of the surface cell, `‖a × b‖ / ‖a‖`,
which is positive: `b` is on the `+y` side. -/
theorem alignFrame_apply_second_pos (ha : a ≠ 0) (hab : crossProduct a b ≠ 0) :
    (alignFrame a b *ᵥ b) 1 =
      Real.sqrt (crossProduct a b ⬝ᵥ crossProduct a b) / Real.sqrt (a ⬝ᵥ a) := by
  have hposa : 0 < Real.sqrt (a ⬝ᵥ a) := sqrt_dotProduct_pos ha
  have hposc : 0 < Real.sqrt (crossProduct a b ⬝ᵥ crossProduct a b) :=
    sqrt_dotProduct_pos hab
  have hsqc : crossProduct a b ⬝ᵥ crossProduct a b
      = Real.sqrt (crossProduct a b ⬝ᵥ crossProduct a b) ^ 2 :=
    (Real.sq_sqrt (dotProduct_self_nonneg _)).symm
  have key : (alignFrame a b *ᵥ b) 1
      = ((Real.sqrt (crossProduct a b ⬝ᵥ crossProduct a b))⁻¹ * (Real.sqrt (a ⬝ᵥ a))⁻¹)
        * (crossProduct (crossProduct a b) a ⬝ᵥ b) := by
    show crossProduct (unitVec (crossProduct a b)) (unitVec a) ⬝ᵥ b = _
    simp [unitVec, crossProduct, dotProduct, Fin.sum_univ_three]
    ring
  rw [key, cross_cross_dotProduct_right]
  set s := Real.sqrt (a ⬝ᵥ a)
  set t := Real.sqrt (crossProduct a b ⬝ᵥ crossProduct a b)
  rw [hsqc]
  field_simp

/-- **The new `z` is the height above the surface plane.**  For the third cell
vector it is positive exactly when the cell is right-handed, which is the
condition `io/orientation.py` establishes before aligning. -/
theorem alignFrame_height (a b c : Fin 3 → ℝ) :
    (alignFrame a b *ᵥ c) 2 =
      crossProduct a b ⬝ᵥ c / Real.sqrt (crossProduct a b ⬝ᵥ crossProduct a b) := by
  show unitVec (crossProduct a b) ⬝ᵥ c = _
  rw [unitVec, smul_dotProduct, smul_eq_mul, div_eq_inv_mul]

theorem alignFrame_height_pos (hab : crossProduct a b ≠ 0) {c : Fin 3 → ℝ}
    (hc : 0 < crossProduct a b ⬝ᵥ c) : 0 < (alignFrame a b *ᵥ c) 2 := by
  rw [alignFrame_height]
  exact div_pos hc (sqrt_dotProduct_pos hab)

end Cellstine
