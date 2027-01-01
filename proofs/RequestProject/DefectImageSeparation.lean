import Mathlib

/-!
# How far a defect is from its periodic images

`defect supercell` and `defect generate --min-image-distance` choose the cell a
point defect is built in by the distance the cell puts between the defect and
the copies of itself that the periodic boundary conditions create.  This file
proves the facts that reading justifies.

* The distance from a defect to its images does not depend on where in the cell
  the defect sits: it is the length of a nonzero lattice translation, and every
  such length occurs.  So "the defect-image separation" is a property of the
  lattice alone — the *first minimum* of the lattice.
* A sublattice separates the images at least as well as the lattice it sits
  in, and two bases of the same lattice give the same separation, so the search
  may enumerate sublattices by any basis it likes.
* Minkowski's convex body theorem caps what a cell of a given size can achieve:
  a three-dimensional lattice of covolume `V` always has a nonzero vector no
  longer than `(6 V / π) ^ (1 / 3)`, and a plane lattice of covolume `A` one no
  longer than `2 √(A / π)`.  This is both the "best possible" figure the report
  prints and the reason the search radius used when sieving candidate
  sublattices is large enough to strike every one of them out.

## Main results

* `Cellstine.imageDistances_eq_latticeNorms`
* `Cellstine.latticeVectors_vecMul_unimodular`, `Cellstine.imageSeparation_basis_change`
* `Cellstine.imageSeparation_sublattice_le`
* `Cellstine.exists_lattice_vector_norm_le_minkowski`
* `Cellstine.exists_plane_lattice_vector_norm_le_minkowski`
-/

namespace Cellstine

open Matrix MeasureTheory Module Submodule
open scoped BigOperators Real

section LatticeVectors

variable {n : ℕ}

/-- The lattice point with integer coordinates `k` in the basis whose rows are
the rows of `L`. -/
noncomputable def latticePoint (L : Matrix (Fin n) (Fin n) ℝ) (k : Fin n → ℤ) :
    EuclideanSpace ℝ (Fin n) :=
  WithLp.toLp 2 ((fun j => (k j : ℝ)) ᵥ* L)

theorem latticePoint_apply (L : Matrix (Fin n) (Fin n) ℝ) (k : Fin n → ℤ) (i : Fin n) :
    latticePoint L k i = ∑ j, (k j : ℝ) * L j i := rfl

/-- The nonzero translations of the lattice with basis rows `L`. -/
noncomputable def latticeVectors (L : Matrix (Fin n) (Fin n) ℝ) :
    Set (EuclideanSpace ℝ (Fin n)) :=
  {v | ∃ k : Fin n → ℤ, k ≠ 0 ∧ v = latticePoint L k}

/-- A defect at `p` and its periodic images are exactly a lattice apart, so the
set of distances from the defect to its images is the set of lengths of nonzero
lattice translations — the same set wherever in the cell the defect sits. -/
theorem imageDistances_eq_latticeNorms (L : Matrix (Fin n) (Fin n) ℝ)
    (p : EuclideanSpace ℝ (Fin n)) :
    {d : ℝ | ∃ v ∈ latticeVectors L, d = dist p (p + v)} =
      {d : ℝ | ∃ v ∈ latticeVectors L, d = ‖v‖} := by
  simp [dist_self_add_right]

/-- The defect-image separation of a lattice: the length of a shortest nonzero
translation. -/
def IsImageSeparation (L : Matrix (Fin n) (Fin n) ℝ) (d : ℝ) : Prop :=
  IsLeast {r : ℝ | ∃ v ∈ latticeVectors L, r = ‖v‖} d

/-- Rewriting the rows of `L` by an integer matrix `A` rewrites the integer
coordinates by `A` as well. -/
theorem latticePoint_intMatrix_mul (A : Matrix (Fin n) (Fin n) ℤ)
    (L : Matrix (Fin n) (Fin n) ℝ) (k : Fin n → ℤ) :
    latticePoint ((A.map (Int.cast : ℤ → ℝ)) * L) k = latticePoint L (k ᵥ* A) := by
  unfold latticePoint
  congr 1
  rw [← vecMul_vecMul]
  congr 1
  funext i
  simp [vecMul, dotProduct, Matrix.map_apply]

/-- Every translation of a supercell is a translation of the host lattice. -/
theorem latticeVectors_supercell_subset (L : Matrix (Fin n) (Fin n) ℝ)
    {M : Matrix (Fin n) (Fin n) ℤ} (hM : M.det ≠ 0) :
    latticeVectors ((M.map (Int.cast : ℤ → ℝ)) * L) ⊆ latticeVectors L := by
  rintro v ⟨k, hk, rfl⟩
  exact ⟨k ᵥ* M, fun h => hk (Matrix.eq_zero_of_vecMul_eq_zero hM h),
    latticePoint_intMatrix_mul M L k⟩

/-- Rewriting the basis by a unimodular integer matrix does not change the
lattice, so the search may enumerate sublattices by whichever basis is
convenient. -/
theorem latticeVectors_vecMul_unimodular (L : Matrix (Fin n) (Fin n) ℝ)
    {U : Matrix (Fin n) (Fin n) ℤ} (hU : IsUnit U.det) :
    latticeVectors ((U.map (Int.cast : ℤ → ℝ)) * L) = latticeVectors L := by
  refine Set.Subset.antisymm (latticeVectors_supercell_subset L hU.ne_zero) ?_
  rintro v ⟨m, hm, rfl⟩
  obtain ⟨u, hu⟩ := (Matrix.isUnit_iff_isUnit_det U).2 hU
  refine ⟨m ᵥ* (↑u⁻¹ : Matrix (Fin n) (Fin n) ℤ), ?_, ?_⟩
  · intro h
    apply hm
    have hm' : m = (m ᵥ* (↑u⁻¹ : Matrix (Fin n) (Fin n) ℤ)) ᵥ* (↑u : Matrix (Fin n) (Fin n) ℤ) := by
      rw [vecMul_vecMul, u.inv_mul, vecMul_one]
    rw [hm', h, zero_vecMul]
  · rw [latticePoint_intMatrix_mul, vecMul_vecMul, ← hu, u.inv_mul, vecMul_one]

/-- Two bases of the same lattice report the same defect-image separation. -/
theorem imageSeparation_basis_change (L : Matrix (Fin n) (Fin n) ℝ)
    {U : Matrix (Fin n) (Fin n) ℤ} (hU : IsUnit U.det) {d : ℝ} :
    IsImageSeparation ((U.map (Int.cast : ℤ → ℝ)) * L) d ↔ IsImageSeparation L d := by
  unfold IsImageSeparation
  rw [latticeVectors_vecMul_unimodular L hU]

/-- Enlarging the cell can only push the images further apart: the separation of
a supercell is at least the separation of the host cell. -/
theorem imageSeparation_sublattice_le (L : Matrix (Fin n) (Fin n) ℝ)
    {M : Matrix (Fin n) (Fin n) ℤ} (hM : M.det ≠ 0) {d e : ℝ}
    (hd : IsImageSeparation L d) (he : IsImageSeparation ((M.map (Int.cast : ℤ → ℝ)) * L) e) :
    d ≤ e := by
  obtain ⟨v, hv, hve⟩ := he.1
  exact hd.2 ⟨v, latticeVectors_supercell_subset L hM hv, hve⟩

end LatticeVectors

section Minkowski

variable {n : ℕ}

/-- The standard orthonormal basis of `EuclideanSpace ℝ (Fin n)`, as a basis. -/
noncomputable def stdBasis (n : ℕ) : Basis (Fin n) ℝ (EuclideanSpace ℝ (Fin n)) :=
  (EuclideanSpace.basisFun (Fin n) ℝ).toBasis

theorem stdBasis_apply (n : ℕ) (j : Fin n) : stdBasis n j = EuclideanSpace.single j (1 : ℝ) := by
  simp [stdBasis]

theorem stdBasis_repr (n : ℕ) (x : EuclideanSpace ℝ (Fin n)) (i : Fin n) :
    (stdBasis n).repr x i = x i := by
  simp [stdBasis, EuclideanSpace.basisFun]

/-- The rows of an invertible matrix `L`, as a basis of `EuclideanSpace ℝ (Fin n)`. -/
noncomputable def rowBasis (L : Matrix (Fin n) (Fin n) ℝ) (h : IsUnit L.det) :
    Basis (Fin n) ℝ (EuclideanSpace ℝ (Fin n)) :=
  (stdBasis n).map (Matrix.toLinearEquiv (stdBasis n) Lᵀ (by rwa [Matrix.det_transpose]))

theorem rowBasis_apply (L : Matrix (Fin n) (Fin n) ℝ) (h : IsUnit L.det) (j i : Fin n) :
    rowBasis L h j i = L j i := by
  have hj : rowBasis L h j = Matrix.toLin (stdBasis n) (stdBasis n) Lᵀ (stdBasis n j) := rfl
  rw [hj, Matrix.toLin_self]
  simp [stdBasis_apply, Finset.sum_apply, Pi.single_apply]

theorem latticePoint_eq_sum (L : Matrix (Fin n) (Fin n) ℝ) (h : IsUnit L.det) (k : Fin n → ℤ) :
    latticePoint L k = ∑ j, k j • rowBasis L h j := by
  ext i
  simp [latticePoint, vecMul, dotProduct, rowBasis_apply, Finset.sum_apply, zsmul_eq_mul]

theorem det_stdBasis_rowBasis (L : Matrix (Fin n) (Fin n) ℝ) (h : IsUnit L.det) :
    (stdBasis n).det (rowBasis L h) = L.det := by
  rw [Basis.det_apply, ← Matrix.det_transpose]
  congr 1
  ext i j
  simp [Matrix.transpose_apply, Basis.toMatrix_apply, stdBasis_repr, rowBasis_apply]

/-- The covolume of the lattice spanned by the rows of `L` is `|det L|`. -/
theorem volume_fundamentalDomain_rowBasis (L : Matrix (Fin n) (Fin n) ℝ) (h : IsUnit L.det) :
    volume (ZSpan.fundamentalDomain (rowBasis L h)) = ENNReal.ofReal |L.det| := by
  rw [ZSpan.measure_fundamentalDomain (rowBasis L h) volume (stdBasis n), det_stdBasis_rowBasis,
    measure_congr (ZSpan.fundamentalDomain_ae_parallelepiped (stdBasis n) volume)]
  simp [stdBasis, OrthonormalBasis.volume_parallelepiped]

/-- **Minkowski's convex body theorem for a crystal lattice.**  If the ball of
radius `r` is at least `2 ^ n` times as big as the cell, the lattice has a
nonzero translation no longer than `r`. -/
theorem exists_latticeVector_norm_le_of_volume [NeZero n]
    (L : Matrix (Fin n) (Fin n) ℝ) (hL : L.det ≠ 0) {r : ℝ}
    (h : ENNReal.ofReal |L.det| * 2 ^ n
        ≤ volume (Metric.closedBall (0 : EuclideanSpace ℝ (Fin n)) r)) :
    ∃ v ∈ latticeVectors L, ‖v‖ ≤ r := by
  have hu : IsUnit L.det := isUnit_iff_ne_zero.mpr hL
  set b := rowBasis L hu with hb
  have _ : Countable (span ℤ (Set.range ⇑b)).toAddSubgroup :=
    inferInstanceAs (Countable (span ℤ (Set.range ⇑b)))
  have fund := ZSpan.isAddFundamentalDomain' b volume
  have hrank : finrank ℝ (EuclideanSpace ℝ (Fin n)) = n := finrank_euclideanSpace_fin
  have h' : volume (ZSpan.fundamentalDomain b) * 2 ^ finrank ℝ (EuclideanSpace ℝ (Fin n))
      ≤ volume (Metric.closedBall (0 : EuclideanSpace ℝ (Fin n)) r) := by
    rw [hrank, hb, volume_fundamentalDomain_rowBasis]
    exact h
  obtain ⟨x, hx0, hxs⟩ :=
    MeasureTheory.exists_ne_zero_mem_lattice_of_measure_mul_two_pow_le_measure fund
      (fun y hy => by simpa using hy) (convex_closedBall _ _) (isCompact_closedBall _ _) h'
  have hmem : (x : EuclideanSpace ℝ (Fin n)) ∈ span ℤ (Set.range ⇑b) := x.2
  obtain ⟨k, hk⟩ := (mem_span_range_iff_exists_fun ℤ).mp hmem
  refine ⟨(x : EuclideanSpace ℝ (Fin n)), ⟨k, ?_, ?_⟩, ?_⟩
  · intro hk0
    exact hx0 (Subtype.ext (by simp [← hk, hk0]))
  · rw [latticePoint_eq_sum L hu, hk]
  · simpa using hxs

/-- **The reach of a cell of a given size, in three dimensions.**  A lattice of
covolume `V` has a nonzero translation no longer than `(6 V / π) ^ (1 / 3)`, so
no supercell of that volume can separate a defect from its images by more.  The
same bound is what makes the sieve used by the search exhaustive: every
candidate sublattice is struck out by a host lattice vector inside this
radius. -/
theorem exists_lattice_vector_norm_le_minkowski (L : Matrix (Fin 3) (Fin 3) ℝ)
    (hL : L.det ≠ 0) :
    ∃ v ∈ latticeVectors L, ‖v‖ ≤ (6 * |L.det| / Real.pi) ^ ((1 : ℝ) / 3) := by
  have hV : 0 < |L.det| := abs_pos.mpr hL
  set r : ℝ := (6 * |L.det| / Real.pi) ^ ((1 : ℝ) / 3) with hrdef
  have hr0 : 0 ≤ r := Real.rpow_nonneg (by positivity) _
  have hr3 : r ^ 3 = 6 * |L.det| / Real.pi := by
    rw [hrdef, ← Real.rpow_natCast ((6 * |L.det| / Real.pi) ^ ((1 : ℝ) / 3)) 3,
      ← Real.rpow_mul (by positivity)]
    norm_num
  refine exists_latticeVector_norm_le_of_volume L hL ?_
  rw [EuclideanSpace.volume_closedBall_fin_three, ← ENNReal.ofReal_pow hr0,
    ← ENNReal.ofReal_mul (by positivity), hr3,
    show (6 * |L.det| / Real.pi) * (Real.pi * 4 / 3) = 8 * |L.det| by
      field_simp; ring,
    show (8 : ℝ) * |L.det| = |L.det| * 8 from mul_comm _ _,
    ENNReal.ofReal_mul hV.le]
  norm_num

/-- **The reach of a cell of a given size, in the plane.**  The in-plane version
used for a slab, whose images along `c` are held apart by vacuum instead. -/
theorem exists_plane_lattice_vector_norm_le_minkowski (L : Matrix (Fin 2) (Fin 2) ℝ)
    (hL : L.det ≠ 0) :
    ∃ v ∈ latticeVectors L, ‖v‖ ≤ 2 * Real.sqrt (|L.det| / Real.pi) := by
  have hV : 0 < |L.det| := abs_pos.mpr hL
  set r : ℝ := 2 * Real.sqrt (|L.det| / Real.pi) with hrdef
  have hr0 : 0 ≤ r := by positivity
  have hr2 : r ^ 2 = 4 * (|L.det| / Real.pi) := by
    rw [hrdef, mul_pow, Real.sq_sqrt (by positivity)]
    norm_num
  refine exists_latticeVector_norm_le_of_volume L hL ?_
  rw [EuclideanSpace.volume_closedBall_fin_two, ← ENNReal.ofReal_pow hr0,
    ← ENNReal.ofReal_mul (by positivity), hr2,
    show 4 * (|L.det| / Real.pi) * Real.pi = |L.det| * 4 by
      field_simp,
    ENNReal.ofReal_mul hV.le]
  norm_num

end Minkowski

end Cellstine
