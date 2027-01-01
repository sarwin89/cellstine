import Mathlib

/-!
# Looking along a direction: the frame the picture is drawn in

`core/directions.py` turns a direction of observation into a frame before any
picture is drawn: it takes the unit vector `n` of the direction, an in-plane
vector `u` built from the cell (the part of the `a` vector perpendicular to
`n`, normalised), and completes it with `v = n × u`.  The structure is then
re-expressed in the rows `(u, v, n)`, so the plan view is what an observer
standing on the axis sees and the third coordinate is the depth along it.

For that picture to be a picture *of the structure*, the change of coordinates
must be a rigid rotation: no distance and no angle may change, and the sense of
the axes must not flip, or the drawing would be a mirror image of the crystal.
This file proves exactly that, and identifies the depth coordinate.

## Main results

* `Cellstine.viewFrame_mul_transpose`, `Cellstine.viewFrame_transpose_mul` —
  the frame is orthogonal: its rows, and its columns, are orthonormal.
* `Cellstine.viewFrame_preserves_dotProduct`,
  `Cellstine.viewFrame_preserves_dist_sq` — it therefore changes no dot product
  and no distance between atoms.
* `Cellstine.viewFrame_det_eq_one` — its determinant is `+1`, so it is a
  rotation and not a reflection: the picture is the crystal, not its mirror
  image.
* `Cellstine.viewFrame_height` — the third coordinate of a rotated position is
  the projection of that position on the direction of observation, which is the
  height the atomic planes are counted by.
* `Cellstine.perp_dotProduct_eq_zero`, `Cellstine.normalise_dotProduct_self` —
  the in-plane vector really is perpendicular to the direction, and normalising
  it makes it a unit vector, so the hypotheses of the results above are met by
  the frame the code builds.
-/

namespace Cellstine

open Matrix

/-- The rows `(u, v, n)` of the observation frame, with `v = n × u`. -/
def viewFrame (u n : Fin 3 → ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  Matrix.of ![u, crossProduct n u, n]

/-- The vector triple product, `a × (b × c) = (a · c) b - (a · b) c`. -/
theorem crossProduct_crossProduct (a b c : Fin 3 → ℝ) :
    crossProduct a (crossProduct b c) = (a ⬝ᵥ c) • b - (a ⬝ᵥ b) • c := by
  funext i
  fin_cases i <;> simp [crossProduct, dotProduct, Fin.sum_univ_three] <;> ring

/-- The three rows of the frame are orthonormal. -/
theorem viewFrame_mul_transpose (u n : Fin 3 → ℝ) (hu : u ⬝ᵥ u = 1) (hn : n ⬝ᵥ n = 1)
    (h : n ⬝ᵥ u = 0) :
    viewFrame u n * (viewFrame u n)ᵀ = 1 := by
  have hun : u ⬝ᵥ n = 0 := by rw [dotProduct_comm]; exact h
  have hcross : crossProduct n u ⬝ᵥ crossProduct n u = 1 := by
    rw [cross_dot_cross, hn, hu, h, hun]; ring
  have hu_c : u ⬝ᵥ crossProduct n u = 0 := dot_cross_self n u
  have hn_c : n ⬝ᵥ crossProduct n u = 0 := dot_self_cross n u
  have hc_u : crossProduct n u ⬝ᵥ u = 0 := by rw [dotProduct_comm]; exact hu_c
  have hc_n : crossProduct n u ⬝ᵥ n = 0 := by rw [dotProduct_comm]; exact hn_c
  have key : ∀ (M : Matrix (Fin 3) (Fin 3) ℝ) (i j : Fin 3), (M * Mᵀ) i j = M i ⬝ᵥ M j :=
    fun _ _ _ => rfl
  ext i j
  rw [key]
  fin_cases i <;> fin_cases j
  · exact hu
  · exact hu_c
  · exact hun
  · exact hc_u
  · exact hcross
  · exact hc_n
  · exact h
  · exact hn_c
  · exact hn

/-- The three columns of the frame are orthonormal as well. -/
theorem viewFrame_transpose_mul (u n : Fin 3 → ℝ) (hu : u ⬝ᵥ u = 1) (hn : n ⬝ᵥ n = 1)
    (h : n ⬝ᵥ u = 0) :
    (viewFrame u n)ᵀ * viewFrame u n = 1 :=
  mul_eq_one_comm.mp (viewFrame_mul_transpose u n hu hn h)

/-- Re-expressing two positions in the frame changes no dot product. -/
theorem viewFrame_preserves_dotProduct (u n : Fin 3 → ℝ) (hu : u ⬝ᵥ u = 1) (hn : n ⬝ᵥ n = 1)
    (h : n ⬝ᵥ u = 0) (x y : Fin 3 → ℝ) :
    (viewFrame u n *ᵥ x) ⬝ᵥ (viewFrame u n *ᵥ y) = x ⬝ᵥ y := by
  rw [dotProduct_mulVec, vecMul_mulVec, viewFrame_transpose_mul u n hu hn h, vecMul_one]

/-- Hence no distance between two atoms changes: the frame is a rigid motion. -/
theorem viewFrame_preserves_dist_sq (u n : Fin 3 → ℝ) (hu : u ⬝ᵥ u = 1) (hn : n ⬝ᵥ n = 1)
    (h : n ⬝ᵥ u = 0) (x y : Fin 3 → ℝ) :
    (viewFrame u n *ᵥ x - viewFrame u n *ᵥ y) ⬝ᵥ (viewFrame u n *ᵥ x - viewFrame u n *ᵥ y) =
      (x - y) ⬝ᵥ (x - y) := by
  rw [← mulVec_sub, viewFrame_preserves_dotProduct u n hu hn h]

/-- The frame is right-handed, so the picture is the crystal and not its mirror image. -/
theorem viewFrame_det_eq_one (u n : Fin 3 → ℝ) (hu : u ⬝ᵥ u = 1) (hn : n ⬝ᵥ n = 1)
    (h : n ⬝ᵥ u = 0) :
    (viewFrame u n).det = 1 := by
  have hback : crossProduct (crossProduct n u) n = u := by
    rw [← cross_anticomm, crossProduct_crossProduct, h, hn]
    simp
  have hdet := triple_product_eq_det u (crossProduct n u) n
  rw [hback] at hdet
  show Matrix.det ![u, crossProduct n u, n] = 1
  rw [← hdet]
  exact hu

/-- The third coordinate in the frame is the height along the direction of observation. -/
theorem viewFrame_height (u n x : Fin 3 → ℝ) : (viewFrame u n *ᵥ x) 2 = n ⬝ᵥ x := rfl

/-- The first coordinate in the frame is the projection on the in-plane axis. -/
theorem viewFrame_first (u n x : Fin 3 → ℝ) : (viewFrame u n *ᵥ x) 0 = u ⬝ᵥ x := rfl

/-- Removing from `a` its component along `n` leaves a vector perpendicular to `n`. -/
theorem perp_dotProduct_eq_zero (a n : Fin 3 → ℝ) (hn : n ⬝ᵥ n = 1) :
    n ⬝ᵥ (a - (a ⬝ᵥ n) • n) = 0 := by
  rw [dotProduct_sub, dotProduct_smul, hn, dotProduct_comm n a]
  simp

/-- Dividing a nonzero vector by its length makes it a unit vector. -/
theorem normalise_dotProduct_self (w : Fin 3 → ℝ) (hw : w ≠ 0) :
    ((Real.sqrt (w ⬝ᵥ w))⁻¹ • w) ⬝ᵥ ((Real.sqrt (w ⬝ᵥ w))⁻¹ • w) = 1 := by
  have hnn : 0 ≤ w ⬝ᵥ w := Finset.sum_nonneg fun i _ => mul_self_nonneg (w i)
  have hpos : 0 < w ⬝ᵥ w :=
    lt_of_le_of_ne hnn (Ne.symm ((dotProduct_self_eq_zero (v := w)).not.mpr hw))
  have hne : Real.sqrt (w ⬝ᵥ w) ≠ 0 := (Real.sqrt_pos.mpr hpos).ne'
  rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]
  field_simp
  exact (Real.sq_sqrt hpos.le).symm

/-- Normalising the perpendicular part keeps it perpendicular. -/
theorem normalise_perp (a n : Fin 3 → ℝ) (hn : n ⬝ᵥ n = 1) (c : ℝ) :
    n ⬝ᵥ (c • (a - (a ⬝ᵥ n) • n)) = 0 := by
  rw [dotProduct_smul, perp_dotProduct_eq_zero a n hn]
  simp

end Cellstine
