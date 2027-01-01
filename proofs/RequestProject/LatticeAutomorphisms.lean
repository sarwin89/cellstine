import Mathlib
import RequestProject.PeriodicGeometry

/-!
# The point group of a lattice, and the search that finds it

`core/symmetry3d.py` computes the point group of a lattice natively: an integer
matrix `W` is an automorphism of the row lattice `L` exactly when it preserves
the metric `G = L Lᵀ`, and the search enumerates the integer vectors of bounded
metric length, keeps those whose lengths and mutual angles match the basis, and
conjugates the answer back from the Niggli-reduced basis it worked in.

This file proves the claims that search rests on.

* `Cellstine.preservesGram_iff_orthogonal` — preserving the metric is exactly
  the statement that the induced Cartesian map is orthogonal, so the matrices
  the search keeps really are rigid motions of the lattice.
* `Cellstine.preservesGram_iff_columns` — the entrywise condition the code
  checks (each column has the length of the basis vector it replaces, and each
  pair of columns has the right inner product) is the metric condition.
* `Cellstine.abs_coord_le_sqrt_gram_inv_diag` — **the enumeration box is
  complete**: an integer vector of squared metric length at most `r` has every
  coordinate bounded by `√(r (G⁻¹)ᵢᵢ)`, which is exactly the box
  `_integer_vectors_within` ranges over.  Nothing is missed.
* `Cellstine.preservesGram_conj` — working in the reduced basis and conjugating
  back is a bijection between the two point groups, so the reduction the search
  performs for speed changes no answer.

Alongside: the automorphisms form a group
(`Cellstine.preservesGram_one`, `Cellstine.preservesGram_mul`,
`Cellstine.preservesGram_inv`) and every one of them is unimodular
(`Cellstine.sq_det_eq_one_of_preservesGram`), which is what lets the code
compare `|det| = 1` as an integer test.

## Main results

* `Cellstine.preservesGram_iff_orthogonal`
* `Cellstine.preservesGram_iff_columns`
* `Cellstine.abs_coord_le_sqrt_gram_inv_diag`
* `Cellstine.preservesGram_conj`
-/

namespace Cellstine

open Matrix

variable {n : ℕ}

/-! ### The metric of a lattice -/

/-- The metric (Gram) matrix of a row lattice: `G i j` is the dot product of the
`i`-th and `j`-th basis vectors. -/
def gram (L : Matrix (Fin n) (Fin n) ℝ) : Matrix (Fin n) (Fin n) ℝ := L * Lᵀ

/-- The metric measures Cartesian length: the squared length of the lattice
vector with fractional coordinates `f` is `f G fᵀ`. -/
theorem gram_quadratic (L : Matrix (Fin n) (Fin n) ℝ) (f : Fin n → ℝ) :
    f ⬝ᵥ (gram L *ᵥ f) = euclidNorm (cartesian L f) ^ 2 := by
  have hnn : (0:ℝ) ≤ ∑ j, cartesian L f j ^ 2 :=
    Finset.sum_nonneg fun _ _ => sq_nonneg _
  rw [euclidNorm, Real.sq_sqrt hnn]
  have hlhs : f ⬝ᵥ (gram L *ᵥ f) = ∑ i, ∑ k, ∑ j, f i * L i j * (L k j * f k) := by
    simp only [gram, dotProduct, Matrix.mulVec, Matrix.mul_apply, Matrix.transpose_apply,
      Finset.mul_sum, Finset.sum_mul, mul_assoc]
  have hrhs : ∑ j, cartesian L f j ^ 2 = ∑ j, ∑ i, ∑ k, f i * L i j * (L k j * f k) := by
    simp only [cartesian, sq, Finset.sum_mul, Finset.mul_sum, mul_assoc]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ =>
      Finset.sum_congr rfl fun _ _ => by ring
  rw [hlhs, hrhs]
  calc ∑ i, ∑ k, ∑ j, f i * L i j * (L k j * f k)
      = ∑ i, ∑ j, ∑ k, f i * L i j * (L k j * f k) :=
        Finset.sum_congr rfl fun _ _ => Finset.sum_comm
    _ = ∑ j, ∑ i, ∑ k, f i * L i j * (L k j * f k) := Finset.sum_comm

/-- The diagonal of the inverse metric is the squared length of the matching
reciprocal vector — the quantity the enumeration box is built from. -/
theorem gram_inv_diag (L : Matrix (Fin n) (Fin n) ℝ) (i : Fin n) :
    (gram L)⁻¹ i i = euclidNorm (reciprocal L i) ^ 2 := by
  have hnn : (0:ℝ) ≤ ∑ j, reciprocal L i j ^ 2 :=
    Finset.sum_nonneg fun _ _ => sq_nonneg _
  rw [euclidNorm, Real.sq_sqrt hnn, gram, Matrix.mul_inv_rev, ← Matrix.transpose_nonsing_inv]
  simp [Matrix.mul_apply, reciprocal, sq]

/-- **The enumeration box is complete.**  Every vector whose squared metric
length is at most `r` has all its coordinates inside the box
`|fᵢ| ≤ √(r (G⁻¹)ᵢᵢ)` that `_integer_vectors_within` ranges over, so the
point-group search misses no candidate column. -/
theorem abs_coord_le_sqrt_gram_inv_diag {L : Matrix (Fin n) (Fin n) ℝ} (hL : IsUnit L.det)
    {f : Fin n → ℝ} {r : ℝ} (hf : f ⬝ᵥ (gram L *ᵥ f) ≤ r) (i : Fin n) :
    |f i| ≤ Real.sqrt (r * (gram L)⁻¹ i i) := by
  have hq : euclidNorm (cartesian L f) ^ 2 ≤ r := by rw [← gram_quadratic]; exact hf
  have hr : 0 ≤ r := le_trans (sq_nonneg _) hq
  have hcart : euclidNorm (cartesian L f) ≤ Real.sqrt r := by
    rw [← Real.sqrt_sq (euclidNorm_nonneg (cartesian L f))]
    exact Real.sqrt_le_sqrt hq
  have hrec : euclidNorm (reciprocal L i) = Real.sqrt ((gram L)⁻¹ i i) := by
    rw [gram_inv_diag L i, Real.sqrt_sq (euclidNorm_nonneg _)]
  calc |f i| ≤ euclidNorm (cartesian L f) * euclidNorm (reciprocal L i) :=
        abs_coord_le_euclidNorm_mul_reciprocal hL f i
    _ ≤ Real.sqrt r * Real.sqrt ((gram L)⁻¹ i i) := by
        rw [hrec]
        exact mul_le_mul_of_nonneg_right hcart (Real.sqrt_nonneg _)
    _ = Real.sqrt (r * (gram L)⁻¹ i i) := (Real.sqrt_mul hr _).symm

/-! ### Metric-preserving matrices -/

/-- `W` preserves the metric `G`: the crystallographic condition for the integer
matrix `W` to be an automorphism of the lattice. -/
def PreservesGram (G W : Matrix (Fin n) (Fin n) ℝ) : Prop := Wᵀ * G * W = G

/-- **The entrywise test.**  Preserving the metric says exactly that column `i`
of `W` has the length of basis vector `i` and that each pair of columns has the
inner product of the matching pair of basis vectors — the test the search
applies to its candidate columns. -/
theorem preservesGram_iff_columns {G W : Matrix (Fin n) (Fin n) ℝ} :
    PreservesGram G W ↔ ∀ i j, Wᵀ i ⬝ᵥ (G *ᵥ Wᵀ j) = G i j := by
  rw [PreservesGram, ← Matrix.ext_iff]
  refine forall_congr' fun i => forall_congr' fun j => ?_
  simp only [Matrix.mul_apply, dotProduct, Matrix.mulVec, Matrix.transpose_apply,
    Finset.mul_sum, Finset.sum_mul, mul_assoc]
  rw [Finset.sum_comm]

/-- **Metric preservation is orthogonality.**  With `A = Lᵀ` the column basis,
the Cartesian map induced by `W` is `R = A W A⁻¹`, and `W` preserves the metric
exactly when `R` is orthogonal: the accepted matrices are rigid motions. -/
theorem preservesGram_iff_orthogonal {L W : Matrix (Fin n) (Fin n) ℝ} (hL : IsUnit L.det) :
    PreservesGram (gram L) W ↔ (Lᵀ * W * (Lᵀ)⁻¹)ᵀ * (Lᵀ * W * (Lᵀ)⁻¹) = 1 := by
  have hA : IsUnit (Lᵀ).det := by rwa [Matrix.det_transpose]
  have hright : Lᵀ * (Lᵀ)⁻¹ = 1 := Matrix.mul_nonsing_inv _ hA
  have hleftA : (Lᵀ)⁻¹ * Lᵀ = 1 := Matrix.nonsing_inv_mul _ hA
  have hleft : L⁻¹ * L = 1 := Matrix.nonsing_inv_mul _ hL
  have htrans : ((Lᵀ)⁻¹)ᵀ = L⁻¹ := by
    rw [Matrix.transpose_nonsing_inv, Matrix.transpose_transpose]
  have hRL : (Lᵀ * W * (Lᵀ)⁻¹) * Lᵀ = Lᵀ * W := by
    rw [Matrix.mul_assoc, hleftA, Matrix.mul_one]
  constructor
  · intro h
    calc (Lᵀ * W * (Lᵀ)⁻¹)ᵀ * (Lᵀ * W * (Lᵀ)⁻¹)
        = ((Lᵀ)⁻¹)ᵀ * (Wᵀ * gram L * W) * (Lᵀ)⁻¹ := by
          simp [gram, Matrix.transpose_mul, Matrix.mul_assoc]
      _ = ((Lᵀ)⁻¹)ᵀ * (L * Lᵀ) * (Lᵀ)⁻¹ := by rw [h, gram]
      _ = 1 := by
          rw [htrans, show L⁻¹ * (L * Lᵀ) = (L⁻¹ * L) * Lᵀ by simp [Matrix.mul_assoc], hleft,
            Matrix.one_mul, hright]
  · intro h
    have hsplit : Wᵀ * gram L * W = (Lᵀ * W)ᵀ * (Lᵀ * W) := by
      simp [gram, Matrix.transpose_mul, Matrix.mul_assoc]
    rw [PreservesGram, hsplit, ← hRL]
    calc (((Lᵀ * W * (Lᵀ)⁻¹) * Lᵀ)ᵀ) * ((Lᵀ * W * (Lᵀ)⁻¹) * Lᵀ)
        = L * ((Lᵀ * W * (Lᵀ)⁻¹)ᵀ * (Lᵀ * W * (Lᵀ)⁻¹)) * Lᵀ := by
          simp [Matrix.transpose_mul, Matrix.mul_assoc]
      _ = gram L := by rw [h]; simp [gram]

/-- An automorphism is unimodular. -/
theorem sq_det_eq_one_of_preservesGram {G W : Matrix (Fin n) (Fin n) ℝ} (hG : G.det ≠ 0)
    (hW : PreservesGram G W) : W.det ^ 2 = 1 := by
  have h := congrArg Matrix.det hW
  rw [Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose] at h
  field_simp at h
  nlinarith [h, sq_nonneg W.det]

theorem preservesGram_one (G : Matrix (Fin n) (Fin n) ℝ) : PreservesGram G 1 := by
  simp [PreservesGram]

theorem preservesGram_mul {G W V : Matrix (Fin n) (Fin n) ℝ} (hW : PreservesGram G W)
    (hV : PreservesGram G V) : PreservesGram G (W * V) := by
  unfold PreservesGram at *
  rw [Matrix.transpose_mul]
  calc Vᵀ * Wᵀ * G * (W * V) = Vᵀ * (Wᵀ * G * W) * V := by
        simp [Matrix.mul_assoc]
    _ = G := by rw [hW, hV]

theorem preservesGram_inv {G W : Matrix (Fin n) (Fin n) ℝ} (hG : G.det ≠ 0)
    (hW : PreservesGram G W) : PreservesGram G W⁻¹ := by
  have hdet : W.det ≠ 0 := by
    intro h
    have hdetG := congrArg Matrix.det hW
    rw [Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose, h] at hdetG
    simp at hdetG
    exact hG hdetG.symm
  have hunit : IsUnit W.det := isUnit_iff_ne_zero.mpr hdet
  have hinv : W * W⁻¹ = 1 := Matrix.mul_nonsing_inv W hunit
  unfold PreservesGram at *
  calc (W⁻¹)ᵀ * G * W⁻¹ = (W⁻¹)ᵀ * (Wᵀ * G * W) * W⁻¹ := by rw [hW]
    _ = ((W * W⁻¹)ᵀ) * G * (W * W⁻¹) := by
        simp [Matrix.transpose_mul, Matrix.mul_assoc]
    _ = G := by rw [hinv]; simp

/-! ### Working in the reduced basis -/

theorem preservesGram_conj_of {G T S W : Matrix (Fin n) (Fin n) ℝ} (hST : S * T = 1)
    (h : PreservesGram (T * G * Tᵀ) W) : PreservesGram G (Tᵀ * W * Sᵀ) := by
  have hTt : Tᵀ * Sᵀ = 1 := by rw [← Matrix.transpose_mul, hST, Matrix.transpose_one]
  unfold PreservesGram at *
  calc (Tᵀ * W * Sᵀ)ᵀ * G * (Tᵀ * W * Sᵀ)
      = S * (Wᵀ * (T * G * Tᵀ) * W) * Sᵀ := by
        simp [Matrix.transpose_mul, Matrix.mul_assoc]
    _ = S * (T * G * Tᵀ) * Sᵀ := by rw [h]
    _ = G := by
        rw [show S * (T * G * Tᵀ) = (S * T) * G * Tᵀ by simp [Matrix.mul_assoc], hST,
          Matrix.one_mul, Matrix.mul_assoc, hTt, Matrix.mul_one]

/-- **Reducing the basis first changes no answer.**  If `T` is unimodular, with
inverse `S`, then the reduced lattice `T L` has metric `T G Tᵀ`, and
`W ↦ Tᵀ W Sᵀ` matches its automorphisms with those of `L` — the conjugation
`core/symmetry3d.py` performs after searching in the Niggli-reduced basis. -/
theorem preservesGram_conj {G T S W : Matrix (Fin n) (Fin n) ℝ} (hTS : T * S = 1)
    (hST : S * T = 1) :
    PreservesGram (T * G * Tᵀ) W ↔ PreservesGram G (Tᵀ * W * Sᵀ) := by
  have hTt : Tᵀ * Sᵀ = 1 := by rw [← Matrix.transpose_mul, hST, Matrix.transpose_one]
  have hSt : Sᵀ * Tᵀ = 1 := by rw [← Matrix.transpose_mul, hTS, Matrix.transpose_one]
  refine ⟨preservesGram_conj_of hST, fun h => ?_⟩
  have hG : S * (T * G * Tᵀ) * Sᵀ = G := by
    rw [show S * (T * G * Tᵀ) = (S * T) * G * Tᵀ by simp [Matrix.mul_assoc], hST,
      Matrix.one_mul, Matrix.mul_assoc, hTt, Matrix.mul_one]
  have hback := preservesGram_conj_of (G := T * G * Tᵀ) (T := S) (S := T) (W := Tᵀ * W * Sᵀ)
    hTS (by rw [hG]; exact h)
  have hsimp : Sᵀ * (Tᵀ * W * Sᵀ) * Tᵀ = W := by
    rw [show Sᵀ * (Tᵀ * W * Sᵀ) = (Sᵀ * Tᵀ) * W * Sᵀ by simp [Matrix.mul_assoc], hSt,
      Matrix.one_mul, Matrix.mul_assoc, hSt, Matrix.mul_one]
  rwa [hsimp] at hback

/-- The reduced lattice really does carry the conjugated metric. -/
theorem gram_mul (T L : Matrix (Fin n) (Fin n) ℝ) : gram (T * L) = T * gram L * Tᵀ := by
  simp [gram, Matrix.transpose_mul, Matrix.mul_assoc]

end Cellstine
