import Mathlib

/-!
# Correctness of Lagrange–Gauss reduction in two dimensions

The Gram search enumerates *reduced* positive-definite Gram forms and bounds
basis lengths by `--max-length`.  That bound is only meaningful because a
Lagrange–Gauss reduced basis realises the successive minima of the lattice: no
lattice vector is shorter than the first basis vector, and no lattice vector
outside `ℤ b₁` is shorter than the second.  Both statements are proved here
directly from the reduction inequalities, in the Gram coordinates
`A = b₁ · b₁`, `B = b₁ · b₂`, `C = b₂ · b₂` that the engine actually stores.

## Main results

* `Cellstine.IsReducedGram` — the Lagrange–Gauss reduction conditions.
* `Cellstine.first_minimum` — `A` is the squared first minimum.
* `Cellstine.second_minimum` — `C` is the squared second minimum.
* `Cellstine.norm_sq_ge_of_reduced` — the same bound for genuine plane vectors.
-/

namespace Cellstine

open Matrix

/-- A Gram triple `(A, B, C)` of a plane lattice basis is Lagrange–Gauss reduced
when the form is positive definite, `A ≤ C`, and `2|B| ≤ A`. -/
structure IsReducedGram (A B C : ℝ) : Prop where
  pos : 0 < A
  le : A ≤ C
  cross : 2 * |B| ≤ A

/-- The squared length of the lattice vector `m b₁ + n b₂`. -/
def gramValue (A B C : ℝ) (m n : ℤ) : ℝ :=
  (m : ℝ) ^ 2 * A + 2 * (m : ℝ) * (n : ℝ) * B + (n : ℝ) ^ 2 * C

theorem one_le_sq_of_ne_zero {m : ℤ} (hm : m ≠ 0) : (1 : ℝ) ≤ (m : ℝ) ^ 2 := by
  have : (1 : ℤ) ≤ m ^ 2 := by
    rcases lt_or_gt_of_ne hm with h | h <;> nlinarith
  exact_mod_cast this

theorem abs_ge_one_of_ne_zero {m : ℤ} (hm : m ≠ 0) : (1 : ℝ) ≤ |(m : ℝ)| := by
  have h : (1 : ℤ) ≤ |m| := Int.one_le_abs (by omega)
  have : ((1 : ℤ) : ℝ) ≤ ((|m| : ℤ) : ℝ) := Int.cast_le.mpr h
  simpa using this

/-- **First successive minimum.**  In a reduced basis no nonzero lattice vector
is shorter than the first basis vector. -/
theorem first_minimum {A B C : ℝ} (h : IsReducedGram A B C) {m n : ℤ}
    (hmn : ¬(m = 0 ∧ n = 0)) : A ≤ gramValue A B C m n := by
  have hA := h.pos
  have hC := h.le
  have hB := h.cross
  set u : ℝ := |(m : ℝ)| with hu
  set v : ℝ := |(n : ℝ)| with hv
  have hu0 : 0 ≤ u := abs_nonneg _
  have hv0 : 0 ≤ v := abs_nonneg _
  have husq : u ^ 2 = (m : ℝ) ^ 2 := sq_abs _
  have hvsq : v ^ 2 = (n : ℝ) ^ 2 := sq_abs _
  -- the cross term is bounded below by `-u v A`
  have hcross : -(u * v * A) ≤ 2 * (m : ℝ) * (n : ℝ) * B := by
    have h1 : |2 * (m : ℝ) * (n : ℝ) * B| = u * v * (2 * |B|) := by
      rw [abs_mul, abs_mul, abs_mul, hu, hv]
      simp
      ring
    have h2 : |2 * (m : ℝ) * (n : ℝ) * B| ≤ u * v * A := by
      rw [h1]
      exact mul_le_mul_of_nonneg_left hB (mul_nonneg hu0 hv0)
    linarith [neg_abs_le (2 * (m : ℝ) * (n : ℝ) * B), h2]
  by_cases hn : n = 0
  · subst hn
    have hm : m ≠ 0 := by tauto
    have := one_le_sq_of_ne_zero hm
    simp only [gramValue, Int.cast_zero]
    nlinarith [hA]
  · have hv1 : 1 ≤ v := abs_ge_one_of_ne_zero (by exact_mod_cast hn)
    have hshape : 1 ≤ u ^ 2 - u * v + v ^ 2 := by
      rcases eq_or_lt_of_le hu0 with h0 | h0
      · nlinarith
      · have hu1 : 1 ≤ u := abs_ge_one_of_ne_zero (by
          intro hzero
          rw [hu, hzero] at h0
          simp at h0)
        nlinarith [sq_nonneg (u - v)]
    have hCA : v ^ 2 * A ≤ v ^ 2 * C := by nlinarith [sq_nonneg v]
    have : A * (u ^ 2 - u * v + v ^ 2) ≤ gramValue A B C m n := by
      simp only [gramValue]
      nlinarith [hcross, hCA, husq, hvsq]
    nlinarith [this, hA, hshape]

/-- **Second successive minimum.**  In a reduced basis every lattice vector
outside `ℤ b₁` is at least as long as the second basis vector. -/
theorem second_minimum {A B C : ℝ} (h : IsReducedGram A B C) {m n : ℤ} (hn : n ≠ 0) :
    C ≤ gramValue A B C m n := by
  have hA := h.pos
  have hC := h.le
  have hB := h.cross
  set u : ℝ := |(m : ℝ)| with hu
  set v : ℝ := |(n : ℝ)| with hv
  have hu0 : 0 ≤ u := abs_nonneg _
  have hv0 : 0 ≤ v := abs_nonneg _
  have husq : u ^ 2 = (m : ℝ) ^ 2 := sq_abs _
  have hvsq : v ^ 2 = (n : ℝ) ^ 2 := sq_abs _
  have hv1 : 1 ≤ v := abs_ge_one_of_ne_zero (by exact_mod_cast hn)
  have hcross : -(u * v * A) ≤ 2 * (m : ℝ) * (n : ℝ) * B := by
    have h1 : |2 * (m : ℝ) * (n : ℝ) * B| = u * v * (2 * |B|) := by
      rw [abs_mul, abs_mul, abs_mul, hu, hv]
      simp
      ring
    have h2 : |2 * (m : ℝ) * (n : ℝ) * B| ≤ u * v * A := by
      rw [h1]
      exact mul_le_mul_of_nonneg_left hB (mul_nonneg hu0 hv0)
    linarith [neg_abs_le (2 * (m : ℝ) * (n : ℝ) * B), h2]
  have hlow : u ^ 2 * A - u * v * A + v ^ 2 * C ≤ gramValue A B C m n := by
    simp only [gramValue]
    nlinarith [hcross, husq, hvsq]
  have hvcast : v = ((|n| : ℤ) : ℝ) := by rw [hv, ← Int.cast_abs]
  have hnabs : 1 ≤ |n| := Int.one_le_abs (by omega)
  have hu1or : u = 0 ∨ 1 ≤ u := by
    rcases eq_or_lt_of_le hu0 with h0 | h0
    · exact Or.inl h0.symm
    · refine Or.inr (abs_ge_one_of_ne_zero ?_)
      intro hzero
      rw [hu, hzero] at h0
      simp at h0
  have hkey : C ≤ u ^ 2 * A - u * v * A + v ^ 2 * C := by
    rcases eq_or_lt_of_le hnabs with h1 | h2
    · have hv1' : v = 1 := by rw [hvcast, ← h1]; norm_num
      rw [hv1']
      rcases hu1or with h0 | h0
      · rw [h0]; ring_nf; linarith
      · nlinarith [mul_nonneg (mul_nonneg hA.le hu0) (sub_nonneg.mpr h0)]
    · have hv2 : (2 : ℝ) ≤ v := by
        rw [hvcast]
        have : (2 : ℤ) ≤ |n| := by omega
        exact_mod_cast this
      have hshape : 1 ≤ u ^ 2 - u * v + v ^ 2 := by
        rcases hu1or with h0 | h0
        · rw [h0]; nlinarith
        · nlinarith [sq_nonneg (u - v)]
      have hv2sq : 1 ≤ v ^ 2 := by nlinarith
      have h3 : (v ^ 2 - 1) * A ≤ (v ^ 2 - 1) * C := by nlinarith
      nlinarith [h3, mul_nonneg hA.le (by linarith [hshape] :
        (0 : ℝ) ≤ u ^ 2 - u * v + v ^ 2 - 1)]
  linarith [hlow, hkey]

/-- The plane-vector form of `Cellstine.first_minimum`: in a reduced basis the
first basis vector is a shortest nonzero lattice vector. -/
theorem norm_sq_ge_of_reduced {b₁ b₂ : Fin 2 → ℝ}
    (h : IsReducedGram (b₁ ⬝ᵥ b₁) (b₁ ⬝ᵥ b₂) (b₂ ⬝ᵥ b₂)) {m n : ℤ} (hmn : ¬(m = 0 ∧ n = 0)) :
    b₁ ⬝ᵥ b₁ ≤ ((m : ℝ) • b₁ + (n : ℝ) • b₂) ⬝ᵥ ((m : ℝ) • b₁ + (n : ℝ) • b₂) := by
  have hexpand : ((m : ℝ) • b₁ + (n : ℝ) • b₂) ⬝ᵥ ((m : ℝ) • b₁ + (n : ℝ) • b₂)
      = gramValue (b₁ ⬝ᵥ b₁) (b₁ ⬝ᵥ b₂) (b₂ ⬝ᵥ b₂) m n := by
    simp only [gramValue, add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul,
      smul_eq_mul, dotProduct_comm b₂ b₁]
    ring
  rw [hexpand]
  exact first_minimum h hmn

end Cellstine
