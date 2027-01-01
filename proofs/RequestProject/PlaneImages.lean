import Mathlib
import RequestProject.PeriodicGeometry

/-!
# Periodic images of a lattice that does not fill space

`RequestProject/PeriodicGeometry.lean` bounds the fractional coordinates of a
displacement by its Cartesian length, and the searches of `core/geometry.py`
restrict their boxes with it.  That file works with a *square* basis: a lattice
of full rank, read in a basis matrix that has an inverse.

The surface code needs the same bound for the in-plane lattice of a slab: two
vectors in three-dimensional space.  There is no inverse then, and
`core/geometry.py::plane_reciprocal_norms` uses the pseudo-inverse instead.
This file proves that this is exactly the right substitute, for any number `k`
of basis vectors in any dimension `n`.

## Main results

* `Cellstine.Plane.abs_coeff_le_euclidNorm_mul_dual` — if `G` is any right
  inverse of the basis `B` (`B * G = 1`), then the `i`-th coefficient of a
  vector of the lattice is bounded by the vector's length times the length of
  the `i`-th column of `G`.  This is the Cauchy-Schwarz bound
  `Cellstine.abs_coord_le_euclidNorm_mul_reciprocal` with the reciprocal basis
  replaced by that column.
* `Cellstine.Plane.abs_shift_le_of_euclidNorm_le` — hence the shifts that can
  reach a cutoff lie in a box, which is what `plane_shift_reach` computes and
  what makes the in-plane neighbour lists of `interface/surface/surface_sites.py`
  complete rather than hopeful.
* `Cellstine.Plane.exists_rightInverse` — such a `G` exists exactly when the
  Gram matrix `B Bᵀ` is invertible, that is when the basis vectors are
  independent, and `Bᵀ (B Bᵀ)⁻¹` -- the Moore-Penrose pseudo-inverse of a matrix
  of full row rank -- is one.  So the pseudo-inverse the implementation calls is
  a legitimate choice, and the bound holds for the norms it returns.

The other half of the in-plane search, that a representative shorter than half
the shortest lattice vector is already the shortest image, needs no new proof:
`Cellstine.euclidNorm_le_of_two_mul_le_shortest` is stated for an arbitrary set
of lattice vectors in `Fin n → ℝ`, so it applies to a plane lattice sitting in
space unchanged.
-/

namespace Cellstine.Plane

open Finset Matrix

variable {k n : ℕ}

/-- The point of the lattice with coefficients `c` in the basis whose rows are
those of `B`. -/
def combo (B : Matrix (Fin k) (Fin n) ℝ) (c : Fin k → ℝ) : Fin n → ℝ :=
  fun j => ∑ i, c i * B i j

lemma combo_eq_vecMul (B : Matrix (Fin k) (Fin n) ℝ) (c : Fin k → ℝ) :
    combo B c = Matrix.vecMul c B := by
  funext j
  simp [combo, Matrix.vecMul, dotProduct]

/-- The `i`-th column of a right inverse of `B`, the stand-in for a reciprocal
basis vector when the lattice does not fill space. -/
def dual (G : Matrix (Fin n) (Fin k) ℝ) (i : Fin k) : Fin n → ℝ := fun j => G j i

/-- Pairing a lattice point with the `i`-th column of a right inverse reads off
its `i`-th coefficient. -/
theorem dot_dual (B : Matrix (Fin k) (Fin n) ℝ) {G : Matrix (Fin n) (Fin k) ℝ}
    (hG : B * G = 1) (c : Fin k → ℝ) (i : Fin k) :
    (∑ j, combo B c j * dual G i j) = c i := by
  have h : Matrix.vecMul (Matrix.vecMul c B) G = c := by
    rw [Matrix.vecMul_vecMul, hG, Matrix.vecMul_one]
  have := congrArg (fun v => v i) h
  simpa [combo_eq_vecMul, Matrix.vecMul, dotProduct, dual] using this

/-- **The coefficient bound.**  A short lattice vector has small coefficients:
each one is bounded by the vector's length times the length of the matching
column of the right inverse. -/
theorem abs_coeff_le_euclidNorm_mul_dual (B : Matrix (Fin k) (Fin n) ℝ)
    {G : Matrix (Fin n) (Fin k) ℝ} (hG : B * G = 1) (c : Fin k → ℝ) (i : Fin k) :
    |c i| ≤ euclidNorm (combo B c) * euclidNorm (dual G i) := by
  rw [← dot_dual B hG c i]
  exact abs_dot_le_euclidNorm_mul _ _

/-- **The box of images.**  Every shift whose lattice vector is no longer than
`cutoff` has coefficients inside the box `plane_shift_reach` enumerates. -/
theorem abs_shift_le_of_euclidNorm_le (B : Matrix (Fin k) (Fin n) ℝ)
    {G : Matrix (Fin n) (Fin k) ℝ} (hG : B * G = 1) {c : Fin k → ℝ} {cutoff : ℝ}
    (h : euclidNorm (combo B c) ≤ cutoff) (i : Fin k) :
    |c i| ≤ cutoff * euclidNorm (dual G i) := by
  refine (abs_coeff_le_euclidNorm_mul_dual B hG c i).trans ?_
  exact mul_le_mul_of_nonneg_right h (euclidNorm_nonneg _)

/-- A right inverse exists exactly when the Gram matrix is invertible -- when the
basis vectors are independent -- and the pseudo-inverse `Bᵀ (B Bᵀ)⁻¹` is one. -/
theorem exists_rightInverse (B : Matrix (Fin k) (Fin n) ℝ)
    (hgram : IsUnit (B * B.transpose).det) :
    B * (B.transpose * (B * B.transpose)⁻¹) = 1 := by
  rw [← Matrix.mul_assoc]
  exact Matrix.mul_nonsing_inv _ hgram

/-- Conversely, a basis with a right inverse has an invertible Gram matrix, so
the pseudo-inverse is available whenever any right inverse is: `B Bᵀ` is
invertible exactly when the basis vectors are independent. -/
theorem isUnit_gram_of_rightInverse (B : Matrix (Fin k) (Fin n) ℝ)
    {G : Matrix (Fin n) (Fin k) ℝ} (hG : B * G = 1) :
    IsUnit (B * B.transpose).det := by
  have hinj : ∀ c : Fin k → ℝ, (B * B.transpose) *ᵥ c = 0 → c = 0 := by
    intro c hc
    have hsym : Matrix.vecMul c (B * B.transpose) = 0 := by
      have : (B * B.transpose).transpose = B * B.transpose := by
        simp [Matrix.transpose_mul]
      rw [← Matrix.mulVec_transpose, this, hc]
    have hzero : Matrix.vecMul (Matrix.vecMul c B) B.transpose = 0 := by
      rwa [Matrix.vecMul_vecMul]
    have hself : dotProduct (Matrix.vecMul c B) (Matrix.vecMul c B) = 0 := by
      have hkey : dotProduct (Matrix.vecMul (Matrix.vecMul c B) B.transpose) c
          = dotProduct (Matrix.vecMul c B) (Matrix.vecMul c B) := by
        calc dotProduct (Matrix.vecMul (Matrix.vecMul c B) B.transpose) c
            = ∑ i, ∑ j, Matrix.vecMul c B j * B i j * c i := by
              simp [dotProduct, Matrix.vecMul, Matrix.transpose_apply, Finset.sum_mul]
          _ = ∑ j, ∑ i, Matrix.vecMul c B j * B i j * c i := Finset.sum_comm
          _ = ∑ j, Matrix.vecMul c B j * ∑ i, c i * B i j := by
              refine Finset.sum_congr rfl fun j _ => ?_
              rw [Finset.mul_sum]
              exact Finset.sum_congr rfl fun i _ => by ring
          _ = dotProduct (Matrix.vecMul c B) (Matrix.vecMul c B) := by
              simp [dotProduct, Matrix.vecMul]
      rw [← hkey, hzero]
      simp
    have hv : Matrix.vecMul c B = 0 := by
      funext j
      have hnn : ∀ i ∈ (Finset.univ : Finset (Fin n)),
          0 ≤ Matrix.vecMul c B i * Matrix.vecMul c B i := fun i _ => mul_self_nonneg _
      have := (Finset.sum_eq_zero_iff_of_nonneg hnn).1 hself j (Finset.mem_univ j)
      simpa [mul_self_eq_zero] using this
    calc c = Matrix.vecMul (Matrix.vecMul c B) G := by
              rw [Matrix.vecMul_vecMul, hG, Matrix.vecMul_one]
      _ = 0 := by rw [hv]; simp
  have hdet : (B * B.transpose).det ≠ 0 := by
    intro hzero
    obtain ⟨c, hc, hcz⟩ := (Matrix.exists_mulVec_eq_zero_iff).2 hzero
    exact hc (hinj c hcz)
  exact isUnit_iff_ne_zero.2 hdet

end Cellstine.Plane
