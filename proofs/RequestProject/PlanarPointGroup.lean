import Mathlib

/-!
# The planar point groups of `core/symmetry2d.py`

`core/symmetry2d.py` detects the integer symmetry operations of a 2D lattice and
then *idealises* the cell so that the operations it reports hold exactly.  Both
halves are used by the moire and interface stages: the twist-angle folding is
only correct if the reported group is the true one, and the Löwner
certification downstream assumes the metric is exactly invariant.  This file
proves what each half rests on.

## Detecting the group

Writing `g` for the metric of the column basis, an operation is an integer
matrix `G` with `Gᵀ g G = g`.

* **The test the code runs is the right one**
  (`Cellstine.gram_preserving_iff_columns`).  `lattice_point_group` does not
  form matrices and multiply them; it pairs up short lattice vectors `u`, `v`
  and keeps the pair when `Q u = g₁₁`, `⟨u, v⟩ = g₁₂` and `Q v = g₂₂`.  Those
  three scalar equations are exactly `Gᵀ g G = g` for the matrix with columns
  `u`, `v`.

* **The enumeration box is complete** (`Cellstine.planarForm_box_bound`).  A
  candidate column has `g`-norm at most `max (g₁₁, g₂₂)`, and
  `_short_vectors` enumerates the integer box `|m| ≤ √(r² g₂₂ / det)`,
  `|n| ≤ √(r² g₁₁ / det)`.  Every vector inside the ellipse lies inside that
  box, so nothing is missed.

* **The determinant filter is automatic in the exact case**
  (`Cellstine.det_sq_eq_one_of_gram_preserving`).  A metric-preserving matrix
  has determinant `±1`; the explicit `|det| == 1` test in the code is what keeps
  the *tolerant* comparison from admitting a near-miss.

* **No five-fold axis** (`Cellstine.planar_trace_sq_le_four`,
  `Cellstine.int_trace_mem_of_sq_le_four`).  The crystallographic restriction:
  a rotation that preserves a positive definite metric has `|tr G| ≤ 2`, and its
  trace is an integer, so `tr G ∈ {-2, -1, 0, 1, 2}` -- the traces of the
  two-, three-, four- and six-fold rotations and the identity.  This is why the
  twelve-element guard in `close_group` is the right order of magnitude, and why
  `equivalence_period_radians` only ever sees those orders.

## Idealising the cell

`symmetrised_basis` replaces the metric by its group average
`ḡ = (1/|Γ|) Σ_Γ Gᵀ g G`.  What that average does is:

* **it is invariant** (`Cellstine.averageMetric_invariant`) -- this is the point,
  and it needs `Γ` to be a *group*, which is why the code closes the detected
  set under multiplication first;
* **it changes nothing that was already ideal**
  (`Cellstine.averageMetric_eq_self`);
* **it is still a metric** (`Cellstine.averageMetric_pos`): the average of a
  positive definite form over a group is positive definite, so the Cholesky
  factorisation the code takes next always exists;
* **it moves no entry further than the group already does**
  (`Cellstine.averageMetric_sub_apply_le`), which is what makes the reported
  deviation a meaningful measure of how far the input was from ideal.

What the average is *not* is the nearest invariant metric in the Frobenius
sense.  The averaging operator `A ↦ (1/|Γ|) Σ Gᵀ A G` is self-adjoint for the
Frobenius inner product only when the group is closed under transposition, which
an integer point group in a non-orthogonal basis is not; for a near-hexagonal
metric the average is strictly farther from the input than the orthogonal
projection onto the invariant metrics.  `tests/test_symmetry2d_idealisation.py`
records that counterexample, so the claim is not reintroduced.
-/

namespace Cellstine

open Matrix

/-! ## The planar quadratic form -/

/-- The quadratic form `Q (m, n)` of the planar metric `[[g₁₁, g₁₂], [g₁₂, g₂₂]]`. -/
def planarForm (g11 g12 g22 m n : ℝ) : ℝ := g11 * m ^ 2 + 2 * g12 * m * n + g22 * n ^ 2

/-- The bilinear pairing of the planar metric `[[g₁₁, g₁₂], [g₁₂, g₂₂]]`. -/
def planarPairing (g11 g12 g22 m n p q : ℝ) : ℝ :=
  g11 * m * p + g12 * (m * q + n * p) + g22 * n * q

/-- The enumeration box of `_short_vectors` misses nothing.

Every integer pair inside the ellipse `Q ≤ r` satisfies both coordinate bounds
that the code derives from the metric, so restricting the sweep to that box
cannot drop a candidate column. -/
theorem planarForm_box_bound {g11 g12 g22 m n r : ℝ} (hdet : 0 < g11 * g22 - g12 ^ 2)
    (hpos : 0 < g11) (h : planarForm g11 g12 g22 m n ≤ r) :
    (g11 * g22 - g12 ^ 2) * m ^ 2 ≤ g22 * r ∧ (g11 * g22 - g12 ^ 2) * n ^ 2 ≤ g11 * r := by
  have hg22 : 0 < g22 := by nlinarith [sq_nonneg g12]
  unfold planarForm at h
  refine ⟨by nlinarith [sq_nonneg (g12 * m + g22 * n)], by nlinarith [sq_nonneg (g11 * m + g12 * n)]⟩

/-- The three scalar equations the search tests are exactly metric preservation.

`lattice_point_group` keeps a pair of short lattice vectors when their two norms
and their pairing reproduce the metric entries; that is `Gᵀ g G = g` for the
matrix whose columns they are. -/
theorem gram_preserving_iff_columns (g11 g12 g22 a b c d : ℝ) :
    (!![a, b; c, d])ᵀ * !![g11, g12; g12, g22] * !![a, b; c, d] = !![g11, g12; g12, g22] ↔
      planarForm g11 g12 g22 a c = g11 ∧
      planarPairing g11 g12 g22 a c b d = g12 ∧
      planarForm g11 g12 g22 b d = g22 := by
  simp only [← Matrix.ext_iff, Fin.forall_fin_two, Matrix.mul_apply, Fin.sum_univ_two,
    Matrix.transpose_apply, planarForm, planarPairing]
  norm_num
  constructor
  · rintro ⟨⟨h1, h2⟩, h3, h4⟩
    exact ⟨by linarith, by linarith, by linarith⟩
  · rintro ⟨h1, h2, h3⟩
    exact ⟨⟨by linarith, by linarith⟩, by linarith, by linarith⟩

/-- A metric-preserving matrix has determinant `±1`, in any dimension. -/
theorem det_sq_eq_one_of_gram_preserving {N : Type*} [Fintype N] [DecidableEq N]
    {g G : Matrix N N ℝ} (hg : g.det ≠ 0) (h : Gᵀ * g * G = g) : G.det ^ 2 = 1 := by
  have hd := congrArg Matrix.det h
  rw [Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose] at hd
  have h2 : (G.det ^ 2 - 1) * g.det = 0 := by ring_nf; ring_nf at hd; linarith
  rcases mul_eq_zero.mp h2 with h3 | h3
  · linarith
  · exact absurd h3 hg

/-! ## The crystallographic restriction -/

/-- Cayley–Hamilton against the metric: for a unimodular planar operation the
first column pairing is half the trace times `g₁₁`. -/
theorem planar_trace_identity {g11 g12 g22 a b c d : ℝ}
    (h1 : planarForm g11 g12 g22 a c = g11)
    (h2 : planarPairing g11 g12 g22 a c b d = g12)
    (h4 : a * d - b * c = 1) :
    g11 * (a + d) = 2 * (g11 * a + g12 * c) := by
  unfold planarForm at h1
  unfold planarPairing at h2
  have hk : g11 * a + g12 * c = g11 * d - g12 * c := by
    linear_combination d * h1 - c * h2 - (a * g11 + c * g12) * h4
  linarith

/-- A rotation that preserves a positive definite planar metric has `|tr| ≤ 2`.

This is the crystallographic restriction: `tr G = 2 cos θ` for the Cartesian
rotation angle `θ`, and the Cauchy–Schwarz inequality for the metric is what
bounds it. -/
theorem planar_trace_sq_le_four {g11 g12 g22 a b c d : ℝ}
    (hdet : 0 < g11 * g22 - g12 ^ 2) (hpos : 0 < g11)
    (h1 : planarForm g11 g12 g22 a c = g11)
    (h2 : planarPairing g11 g12 g22 a c b d = g12)
    (h4 : a * d - b * c = 1) :
    (a + d) ^ 2 ≤ 4 := by
  have hd := planar_trace_identity h1 h2 h4
  unfold planarForm at h1
  have hcs : (g11 * a + g12 * c) ^ 2 ≤ g11 * g11 := by nlinarith [sq_nonneg c]
  have hg : (0:ℝ) < g11 ^ 2 := by positivity
  have hsq : g11 ^ 2 * (a + d) ^ 2 ≤ g11 ^ 2 * 4 := by
    have e1 : g11 ^ 2 * (a + d) ^ 2 = (g11 * (a + d)) ^ 2 := by ring
    rw [e1, hd]
    nlinarith [hcs]
  exact le_of_mul_le_mul_left hsq hg

/-- An integer trace bounded by two takes one of five values.

Together with `Cellstine.planar_trace_sq_le_four` this is the statement that a
planar lattice rotation has order `1`, `2`, `3`, `4` or `6`: there is no
five-fold axis for the twist folding to miss. -/
theorem int_trace_mem_of_sq_le_four {a d : ℤ} (h : ((a : ℝ) + d) ^ 2 ≤ 4) :
    a + d = -2 ∨ a + d = -1 ∨ a + d = 0 ∨ a + d = 1 ∨ a + d = 2 := by
  have h2 : ((a + d : ℤ) : ℝ) ^ 2 ≤ 4 := by push_cast; linarith
  have h3 : (a + d) ^ 2 ≤ 4 := by exact_mod_cast h2
  have hle : a + d ≤ 2 := by nlinarith
  have hge : -2 ≤ a + d := by nlinarith
  omega

/-! ## The group average that idealises the cell -/

section Average

variable {N : Type*} [Fintype N] [DecidableEq N]
variable {G : Type*} [Group G] [Fintype G]

omit [DecidableEq N] in
private theorem dotProduct_smul_right (c : ℝ) (v w : N → ℝ) : v ⬝ᵥ (c • w) = c * (v ⬝ᵥ w) := by
  simp [dotProduct, Finset.mul_sum, mul_left_comm]

/-- The group average `(1/|G|) Σ ρ(x)ᵀ g ρ(x)` of a metric, which is what
`symmetrised_basis` computes before factorising. -/
noncomputable def averageMetric (rho : G →* Matrix N N ℝ) (g : Matrix N N ℝ) : Matrix N N ℝ :=
  (Fintype.card G : ℝ)⁻¹ • ∑ x : G, (rho x)ᵀ * g * rho x

/-- Every element of the group preserves the averaged metric exactly.  This is
why the detected operations have to be closed under multiplication first. -/
theorem averageMetric_invariant (rho : G →* Matrix N N ℝ) (g : Matrix N N ℝ) (h : G) :
    (rho h)ᵀ * averageMetric rho g * rho h = averageMetric rho g := by
  unfold averageMetric
  rw [Matrix.mul_smul, Matrix.smul_mul, Finset.mul_sum, Finset.sum_mul]
  congr 1
  rw [← Equiv.sum_comp (Equiv.mulRight h) (fun x : G => (rho x)ᵀ * g * rho x)]
  refine Finset.sum_congr rfl fun x _ => ?_
  simp [Equiv.mulRight, map_mul, Matrix.transpose_mul, Matrix.mul_assoc]

/-- An already invariant metric is returned untouched: an ideal cell in, the
same ideal cell out. -/
theorem averageMetric_eq_self (rho : G →* Matrix N N ℝ) (g : Matrix N N ℝ)
    (hinv : ∀ x : G, (rho x)ᵀ * g * rho x = g) : averageMetric rho g = g := by
  unfold averageMetric
  simp only [hinv, Finset.sum_const, Finset.card_univ]
  rw [← Nat.cast_smul_eq_nsmul ℝ, smul_smul]
  simp [Fintype.card_ne_zero]

/-- The quadratic form of the average is the average of the quadratic forms
along the orbit of the vector. -/
theorem averageMetric_quadratic (rho : G →* Matrix N N ℝ) (g : Matrix N N ℝ) (v : N → ℝ) :
    v ⬝ᵥ (averageMetric rho g *ᵥ v)
      = (Fintype.card G : ℝ)⁻¹ * ∑ x : G, (rho x *ᵥ v) ⬝ᵥ (g *ᵥ (rho x *ᵥ v)) := by
  unfold averageMetric
  rw [smul_mulVec, dotProduct_smul_right]
  congr 1
  rw [Matrix.sum_mulVec, dotProduct_sum]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec,
    Matrix.vecMul_transpose]

/-- The average of a positive definite metric is positive definite, so the
Cholesky factorisation `symmetrised_basis` takes next always exists. -/
theorem averageMetric_pos (rho : G →* Matrix N N ℝ) (g : Matrix N N ℝ)
    (hg : ∀ w : N → ℝ, w ≠ 0 → 0 < w ⬝ᵥ (g *ᵥ w)) {v : N → ℝ} (hv : v ≠ 0) :
    0 < v ⬝ᵥ (averageMetric rho g *ᵥ v) := by
  have hne : ∀ x : G, rho x *ᵥ v ≠ 0 := by
    intro x h
    apply hv
    have hx : rho x⁻¹ * rho x = 1 := by rw [← map_mul, inv_mul_cancel, map_one]
    have hz : (rho x⁻¹ * rho x) *ᵥ v = 0 := by
      rw [← Matrix.mulVec_mulVec, h, Matrix.mulVec_zero]
    rwa [hx, Matrix.one_mulVec] at hz
  rw [averageMetric_quadratic]
  have hcard : (0:ℝ) < (Fintype.card G : ℝ)⁻¹ := by
    have := Fintype.card_pos (α := G)
    positivity
  exact mul_pos hcard (Finset.sum_pos (fun x _ => hg _ (hne x)) Finset.univ_nonempty)

/-- Averaging moves no metric entry further than the group already moves it, so
the deviation the code reports is a fair measure of how far the input cell was
from an ideal one. -/
theorem averageMetric_sub_apply_le (rho : G →* Matrix N N ℝ) (g : Matrix N N ℝ) {e : ℝ}
    (h : ∀ (x : G) (i j : N), |((rho x)ᵀ * g * rho x - g) i j| ≤ e) (i j : N) :
    |(averageMetric rho g - g) i j| ≤ e := by
  have hNpos : (0:ℝ) < (Fintype.card G : ℝ) := by
    have := Fintype.card_pos (α := G)
    positivity
  have hval : (averageMetric rho g - g) i j
      = (Fintype.card G : ℝ)⁻¹ * ∑ x : G, (((rho x)ᵀ * g * rho x) i j - g i j) := by
    simp only [averageMetric, Matrix.sub_apply, Matrix.smul_apply, Matrix.sum_apply,
      smul_eq_mul, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
      mul_sub]
    field_simp
  rw [hval, abs_mul, abs_of_pos (by positivity : (0:ℝ) < (Fintype.card G : ℝ)⁻¹)]
  have hbound : |∑ x : G, (((rho x)ᵀ * g * rho x) i j - g i j)| ≤ (Fintype.card G : ℝ) * e := by
    calc |∑ x : G, (((rho x)ᵀ * g * rho x) i j - g i j)|
        ≤ ∑ x : G, |((rho x)ᵀ * g * rho x) i j - g i j| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _x : G, e := Finset.sum_le_sum fun x _ => by
            simpa [Matrix.sub_apply] using h x i j
      _ = (Fintype.card G : ℝ) * e := by simp [Finset.card_univ, mul_comm]
  calc (Fintype.card G : ℝ)⁻¹ * |∑ x : G, (((rho x)ᵀ * g * rho x) i j - g i j)|
      ≤ (Fintype.card G : ℝ)⁻¹ * ((Fintype.card G : ℝ) * e) :=
        mul_le_mul_of_nonneg_left hbound (by positivity)
    _ = e := by field_simp

end Average

end Cellstine
