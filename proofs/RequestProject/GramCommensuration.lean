import Mathlib

/-!
# Gram-form commensuration for bilayer moiré supercells

This file formalises the mathematics that the CELLSTINE Gram search
(`moire/search/gram.py`) relies on.

A two–dimensional layer is described by a nonsingular Cartesian column basis
`A : Matrix (Fin 2) (Fin 2) ℝ`.  An integer supercell matrix `M` turns it into
the supercell basis `A * M`, and the search compares the two supercell bases
`X = A_top * M` and `Y = A_bot * N` only through their **Gram forms**
`Xᵀ * X` and `Yᵀ * Y`.

Everything below is stated for an arbitrary finite index type, because none of
the arguments are two-dimensional; the twist-angle statements that genuinely
need dimension two live in `RequestProject.Rotation2D`.

## Main results

* `Cellstine.gramForm_eq_dotProduct` — the Gram matrix *is* the quadratic form
  `v ↦ ‖X v‖²`.
* `Cellstine.gram_eq_iff_exists_orthogonal` — two supercells have equal Gram
  matrices iff they differ by an orthogonal map.  This is the exact sense in
  which "equal Gram forms" means "commensurate with zero strain".
* `Cellstine.upper_loewner_iff_deformation_bound`,
  `Cellstine.lower_loewner_iff_deformation_bound`,
  `Cellstine.loewner_sandwich_iff_deformation_sandwich` — the Löwner
  inequalities used to join the two Gram families are equivalent to a bound on
  the *relative deformation* `T = X Y⁻¹`.  This justifies searching in Gram
  space rather than in deformation space.
* `Cellstine.abs_le_exp_of_deformation_bound` — under that bound every
  principal stretch of the relative deformation lies in `[exp (-e), exp e]`.
* `Cellstine.abs_log_le_iff_mem_exp_interval` — a budget `e` on principal
  *logarithmic* (Hencky) strain is exactly the stretch window
  `[exp (-e), exp e]` documented in `moire/MOIRE_SEARCH.md`.
-/

namespace Cellstine

open Matrix

variable {n : Type*} [Fintype n]

/-- The quadratic form of a Cartesian basis `X`: the squared Euclidean length of
the Cartesian vector `X v` attached to the integer (or real) coordinate `v`. -/
def gramForm (X : Matrix n n ℝ) (v : n → ℝ) : ℝ := (X *ᵥ v) ⬝ᵥ (X *ᵥ v)

/-- The Gram matrix `Xᵀ X` represents the quadratic form `v ↦ ‖X v‖²`. -/
theorem gramForm_eq_dotProduct (X : Matrix n n ℝ) (v : n → ℝ) :
    gramForm X v = v ⬝ᵥ ((Xᵀ * X) *ᵥ v) := by
  rw [gramForm, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose,
    dotProduct_comm]

theorem dotProduct_self_nonneg' (v : n → ℝ) : 0 ≤ v ⬝ᵥ v := by
  simpa using dotProduct_self_star_nonneg v

theorem gramForm_nonneg (X : Matrix n n ℝ) (v : n → ℝ) : 0 ≤ gramForm X v :=
  dotProduct_self_nonneg' _

/-- Composing a basis with a matrix composes the quadratic forms. -/
theorem gramForm_mul (X Y : Matrix n n ℝ) (v : n → ℝ) :
    gramForm (X * Y) v = gramForm X (Y *ᵥ v) := by
  rw [gramForm, gramForm, Matrix.mulVec_mulVec]

/-- **Gram rigidity.** Two bases have the same Gram matrix exactly when they
differ by an orthogonal transformation.  Equal Gram forms therefore mean that
the two supercells are congruent — the pair is commensurate with no strain, and
the residual freedom is precisely the twist. -/
theorem gram_eq_iff_exists_orthogonal [DecidableEq n] (X Y : Matrix n n ℝ) (hY : IsUnit Y.det) :
    Xᵀ * X = Yᵀ * Y ↔ ∃ Q : Matrix n n ℝ, Qᵀ * Q = 1 ∧ X = Q * Y := by
  constructor
  · intro h
    refine ⟨X * Y⁻¹, ?_, ?_⟩
    · have hinv : Y⁻¹ᵀ * Yᵀ = 1 := by
        rw [← Matrix.transpose_mul, Matrix.mul_nonsing_inv Y hY, Matrix.transpose_one]
      calc (X * Y⁻¹)ᵀ * (X * Y⁻¹) = Y⁻¹ᵀ * (Xᵀ * X) * Y⁻¹ := by
            rw [Matrix.transpose_mul]; noncomm_ring
        _ = Y⁻¹ᵀ * (Yᵀ * Y) * Y⁻¹ := by rw [h]
        _ = (Y⁻¹ᵀ * Yᵀ) * (Y * Y⁻¹) := by noncomm_ring
        _ = 1 := by rw [hinv, Matrix.mul_nonsing_inv Y hY, Matrix.one_mul]
    · rw [Matrix.mul_assoc, Matrix.nonsing_inv_mul Y hY, Matrix.mul_one]
  · rintro ⟨Q, hQ, rfl⟩
    rw [Matrix.transpose_mul]
    calc Yᵀ * Qᵀ * (Q * Y) = Yᵀ * (Qᵀ * Q) * Y := by noncomm_ring
      _ = Yᵀ * Y := by rw [hQ, Matrix.mul_one]

/-- The relative deformation carrying the bottom supercell onto the top one. -/
noncomputable def relativeDeformation [DecidableEq n] (X Y : Matrix n n ℝ) : Matrix n n ℝ := X * Y⁻¹

theorem relativeDeformation_mulVec [DecidableEq n] (X Y : Matrix n n ℝ) (hY : IsUnit Y.det) (v : n → ℝ) :
    relativeDeformation X Y *ᵥ (Y *ᵥ v) = X *ᵥ v := by
  rw [relativeDeformation, Matrix.mulVec_mulVec, Matrix.mul_assoc,
    Matrix.nonsing_inv_mul Y hY, Matrix.mul_one]

/-- **Upper Löwner inequality = upper bound on the relative deformation.**
`Xᵀ X ⪯ c · Yᵀ Y` (as quadratic forms) holds exactly when the relative
deformation `X Y⁻¹` shrinks squared lengths by at most `c`. -/
theorem upper_loewner_iff_deformation_bound [DecidableEq n] (X Y : Matrix n n ℝ) (hY : IsUnit Y.det) (c : ℝ) :
    (∀ v, gramForm X v ≤ c * gramForm Y v) ↔
      (∀ w, gramForm (relativeDeformation X Y) w ≤ c * (w ⬝ᵥ w)) := by
  constructor
  · intro h w
    have hv := h (Y⁻¹ *ᵥ w)
    rw [show gramForm X (Y⁻¹ *ᵥ w) = gramForm (relativeDeformation X Y) w by
        rw [relativeDeformation, gramForm_mul],
      show gramForm Y (Y⁻¹ *ᵥ w) = w ⬝ᵥ w by
        rw [← gramForm_mul, Matrix.mul_nonsing_inv Y hY, gramForm, Matrix.one_mulVec]] at hv
    exact hv
  · intro h v
    have hw := h (Y *ᵥ v)
    rwa [show gramForm (relativeDeformation X Y) (Y *ᵥ v) = gramForm X v by
        rw [gramForm, gramForm, relativeDeformation_mulVec X Y hY],
      show (Y *ᵥ v) ⬝ᵥ (Y *ᵥ v) = gramForm Y v from rfl] at hw

/-- **Lower Löwner inequality = lower bound on the relative deformation.** -/
theorem lower_loewner_iff_deformation_bound [DecidableEq n] (X Y : Matrix n n ℝ) (hY : IsUnit Y.det) (c : ℝ) :
    (∀ v, c * gramForm Y v ≤ gramForm X v) ↔
      (∀ w, c * (w ⬝ᵥ w) ≤ gramForm (relativeDeformation X Y) w) := by
  constructor
  · intro h w
    have hv := h (Y⁻¹ *ᵥ w)
    rw [show gramForm X (Y⁻¹ *ᵥ w) = gramForm (relativeDeformation X Y) w by
        rw [relativeDeformation, gramForm_mul],
      show gramForm Y (Y⁻¹ *ᵥ w) = w ⬝ᵥ w by
        rw [← gramForm_mul, Matrix.mul_nonsing_inv Y hY, gramForm, Matrix.one_mulVec]] at hv
    exact hv
  · intro h v
    have hw := h (Y *ᵥ v)
    rwa [show gramForm (relativeDeformation X Y) (Y *ᵥ v) = gramForm X v by
        rw [gramForm, gramForm, relativeDeformation_mulVec X Y hY],
      show (Y *ᵥ v) ⬝ᵥ (Y *ᵥ v) = gramForm Y v from rfl] at hw

/-- **The Löwner sandwich used by the Gram join.**  A strain budget `e` on
principal logarithmic strain enters the search as the pair of Löwner
inequalities `exp (-2e) · Yᵀ Y ⪯ Xᵀ X ⪯ exp (2e) · Yᵀ Y`, and this is
equivalent to bounding the relative deformation `X Y⁻¹` by the stretch window
`[exp (-e), exp e]`. -/
theorem loewner_sandwich_iff_deformation_sandwich [DecidableEq n] (X Y : Matrix n n ℝ) (hY : IsUnit Y.det)
    (e : ℝ) :
    (∀ v, Real.exp (-(2 * e)) * gramForm Y v ≤ gramForm X v ∧
        gramForm X v ≤ Real.exp (2 * e) * gramForm Y v) ↔
      (∀ w, Real.exp (-(2 * e)) * (w ⬝ᵥ w) ≤ gramForm (relativeDeformation X Y) w ∧
        gramForm (relativeDeformation X Y) w ≤ Real.exp (2 * e) * (w ⬝ᵥ w)) := by
  constructor
  · intro h w
    exact ⟨(lower_loewner_iff_deformation_bound X Y hY _).mp (fun v => (h v).1) w,
      (upper_loewner_iff_deformation_bound X Y hY _).mp (fun v => (h v).2) w⟩
  · intro h v
    exact ⟨(lower_loewner_iff_deformation_bound X Y hY _).mpr (fun w => (h w).1) v,
      (upper_loewner_iff_deformation_bound X Y hY _).mpr (fun w => (h w).2) v⟩

/-- **Principal stretches obey the budget.**  If the relative deformation `T`
satisfies the upper Löwner bound with constant `exp (2e)`, then every real
eigenvalue of `T` — every principal stretch along an eigendirection — has
modulus at most `exp e`. -/
theorem abs_le_exp_of_deformation_bound (T : Matrix n n ℝ) (e lam : ℝ) (v : n → ℝ) (hv : v ≠ 0)
    (hT : ∀ w, gramForm T w ≤ Real.exp (2 * e) * (w ⬝ᵥ w)) (hlam : T *ᵥ v = lam • v) :
    |lam| ≤ Real.exp e := by
  have hpos : 0 < v ⬝ᵥ v := by
    rcases lt_or_eq_of_le (dotProduct_self_nonneg' v) with h | h
    · exact h
    · exact absurd (dotProduct_self_eq_zero.mp h.symm) hv
  have hquad : gramForm T v = lam ^ 2 * (v ⬝ᵥ v) := by
    rw [gramForm, hlam, dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul]
    ring
  have hle : lam ^ 2 * (v ⬝ᵥ v) ≤ Real.exp (2 * e) * (v ⬝ᵥ v) := hquad ▸ hT v
  have hsq : lam ^ 2 ≤ (Real.exp e) ^ 2 := by
    have := le_of_mul_le_mul_right (by linarith [hle] : lam ^ 2 * (v ⬝ᵥ v) ≤
      Real.exp (2 * e) * (v ⬝ᵥ v)) hpos
    calc lam ^ 2 ≤ Real.exp (2 * e) := this
      _ = (Real.exp e) ^ 2 := by rw [← Real.exp_nat_mul]; ring_nf
  exact abs_le_of_sq_le_sq hsq (Real.exp_pos e).le

/-- **Hencky strain budget = stretch window.**  For a positive principal stretch
`lam`, the logarithmic-strain bound `|log lam| ≤ e` used throughout the CELLSTINE
moiré CLI is exactly `exp (-e) ≤ lam ≤ exp e`. -/
theorem abs_log_le_iff_mem_exp_interval {lam e : ℝ} (hlam : 0 < lam) :
    |Real.log lam| ≤ e ↔ Real.exp (-e) ≤ lam ∧ lam ≤ Real.exp e := by
  rw [abs_le]
  constructor
  · rintro ⟨h1, h2⟩
    refine ⟨?_, ?_⟩
    · calc Real.exp (-e) ≤ Real.exp (Real.log lam) := Real.exp_le_exp.mpr h1
        _ = lam := Real.exp_log hlam
    · calc lam = Real.exp (Real.log lam) := (Real.exp_log hlam).symm
        _ ≤ Real.exp e := Real.exp_le_exp.mpr h2
  · rintro ⟨h1, h2⟩
    exact ⟨by rw [← Real.log_exp (-e)]; exact Real.log_le_log (Real.exp_pos _) h1,
      by rw [← Real.log_exp e]; exact Real.log_le_log hlam h2⟩

end Cellstine
