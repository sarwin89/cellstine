import RequestProject.GramCommensuration

/-!
# The twist angle of a commensurate bilayer is well defined

`RequestProject.GramCommensuration` shows that two supercells with equal Gram
matrices differ by an orthogonal map.  In two dimensions an orientation
preserving orthogonal map is a rotation, so that map is a *twist*, and the twist
angle reported by `moire find` is a genuine invariant of the accepted pair of
integer supercell matrices rather than an input of the search.

## Main results

* `Cellstine.exists_angle_of_special_orthogonal` — every `2 × 2` matrix with
  `Qᵀ Q = 1` and `det Q = 1` is a rotation matrix.
* `Cellstine.exists_twist_angle` — if `Xᵀ X = Yᵀ Y` and the two bases have
  determinants of the same sign, then `X` is `Y` rotated by some angle.
* `Cellstine.twist_angle_unique` — that angle is unique modulo `2π`.
* `Cellstine.det_supercell` — the signed area of a supercell is `det M` times
  the signed area of the primitive cell, the identity behind the reported
  per-layer atom counts.
-/

namespace Cellstine

open Matrix

/-- The counter-clockwise rotation matrix by `θ`. -/
noncomputable def rotation (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![Real.cos θ, -Real.sin θ; Real.sin θ, Real.cos θ]

@[simp] theorem rotation_transpose_mul_self (θ : ℝ) : (rotation θ)ᵀ * rotation θ = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [rotation, Matrix.mul_apply, Fin.sum_univ_two] <;>
    nlinarith [Real.sin_sq_add_cos_sq θ]

@[simp] theorem det_rotation (θ : ℝ) : (rotation θ).det = 1 := by
  rw [rotation, Matrix.det_fin_two_of]
  nlinarith [Real.sin_sq_add_cos_sq θ]

/-- Given `a² + c² = 1` there is an angle with cosine `a` and sine `c`. -/
theorem exists_cos_sin {a c : ℝ} (h : a ^ 2 + c ^ 2 = 1) :
    ∃ θ : ℝ, Real.cos θ = a ∧ Real.sin θ = c := by
  set z : ℂ := ⟨a, c⟩ with hz
  have hn : ‖z‖ = 1 := by
    rw [Complex.norm_def, Complex.normSq_mk, show a * a + c * c = 1 by nlinarith]
    exact Real.sqrt_one
  have hz0 : z ≠ 0 := by
    intro h0
    rw [h0] at hn
    simp at hn
  refine ⟨Complex.arg z, ?_, ?_⟩
  · rw [Complex.cos_arg hz0, hn]; simp [hz]
  · rw [Complex.sin_arg, hn]; simp [hz]

/-- **Classification of `SO(2)`.**  A `2 × 2` orthogonal matrix of determinant
one is a rotation. -/
theorem exists_angle_of_special_orthogonal {Q : Matrix (Fin 2) (Fin 2) ℝ}
    (hQ : Qᵀ * Q = 1) (hdet : Q.det = 1) : ∃ θ : ℝ, Q = rotation θ := by
  have e00 : Q 0 0 * Q 0 0 + Q 1 0 * Q 1 0 = 1 := by
    have := congrArg (fun M => M 0 0) hQ
    simpa [Matrix.mul_apply, Fin.sum_univ_two, Matrix.one_apply] using this
  have e11 : Q 0 1 * Q 0 1 + Q 1 1 * Q 1 1 = 1 := by
    have := congrArg (fun M => M 1 1) hQ
    simpa [Matrix.mul_apply, Fin.sum_univ_two, Matrix.one_apply] using this
  have e01 : Q 0 0 * Q 0 1 + Q 1 0 * Q 1 1 = 0 := by
    have := congrArg (fun M => M 0 1) hQ
    simpa [Matrix.mul_apply, Fin.sum_univ_two, Matrix.one_apply] using this
  have hd : Q 0 0 * Q 1 1 - Q 0 1 * Q 1 0 = 1 := by
    rw [Matrix.det_fin_two] at hdet; exact hdet
  have hdd : Q 1 1 = Q 0 0 := by
    have key : Q 1 1 = Q 1 1 * (Q 0 0 * Q 0 0 + Q 1 0 * Q 1 0) := by rw [e00]; ring
    have expand : Q 1 1 * (Q 0 0 * Q 0 0 + Q 1 0 * Q 1 0)
        = Q 0 0 * (Q 0 0 * Q 1 1 - Q 0 1 * Q 1 0)
          + Q 1 0 * (Q 0 0 * Q 0 1 + Q 1 0 * Q 1 1) := by ring
    rw [key, expand, hd, e01]; ring
  have hbc : Q 0 1 = -Q 1 0 := by
    have key : Q 0 1 = Q 0 1 * (Q 0 0 * Q 0 0 + Q 1 0 * Q 1 0) := by rw [e00]; ring
    have expand : Q 0 1 * (Q 0 0 * Q 0 0 + Q 1 0 * Q 1 0)
        = Q 0 0 * (Q 0 0 * Q 0 1 + Q 1 0 * Q 1 1)
          - Q 1 0 * (Q 0 0 * Q 1 1 - Q 0 1 * Q 1 0) := by ring
    rw [key, expand, hd, e01]; ring
  obtain ⟨θ, hcos, hsin⟩ := exists_cos_sin (a := Q 0 0) (c := Q 1 0) (by nlinarith [e00])
  refine ⟨θ, ?_⟩
  ext i j
  fin_cases i <;> fin_cases j <;> simp [rotation, hcos, hsin, hdd, hbc]

/-- **The twist is a rotation.**  Two supercells with the same Gram matrix and
determinants of the same sign are related by a rotation. -/
theorem exists_twist_angle {X Y : Matrix (Fin 2) (Fin 2) ℝ} (hY : IsUnit Y.det)
    (hgram : Xᵀ * X = Yᵀ * Y) (hsign : 0 < X.det * Y.det) :
    ∃ θ : ℝ, X = rotation θ * Y := by
  obtain ⟨Q, hQ, rfl⟩ := (gram_eq_iff_exists_orthogonal X Y hY).mp hgram
  have hQdet : Q.det = 1 := by
    have hsq : Q.det * Q.det = 1 := by
      have := congrArg Matrix.det hQ
      rwa [Matrix.det_mul, Matrix.det_transpose, Matrix.det_one] at this
    rcases mul_self_eq_one_iff.mp hsq with h | h
    · exact h
    · exfalso
      rw [Matrix.det_mul, h] at hsign
      have hne : Y.det ≠ 0 := isUnit_iff_ne_zero.mp hY
      nlinarith [hsign, mul_self_pos.mpr hne]
  obtain ⟨θ, hθ⟩ := exists_angle_of_special_orthogonal hQ hQdet
  exact ⟨θ, by rw [hθ]⟩

/-- The twist angle is unique modulo `2π`. -/
theorem twist_angle_unique {Y : Matrix (Fin 2) (Fin 2) ℝ} (hY : IsUnit Y.det) {θ ψ : ℝ}
    (h : rotation θ * Y = rotation ψ * Y) : ∃ k : ℤ, θ = ψ + k * (2 * Real.pi) := by
  have hrot : rotation θ = rotation ψ := by
    have := congrArg (fun M => M * Y⁻¹) h
    simpa [Matrix.mul_assoc, Matrix.mul_nonsing_inv Y hY] using this
  have hcos : Real.cos θ = Real.cos ψ := by
    have := congrArg (fun M => M 0 0) hrot
    simpa [rotation] using this
  have hsin : Real.sin θ = Real.sin ψ := by
    have := congrArg (fun M => M 1 0) hrot
    simpa [rotation] using this
  have := Real.Angle.cos_sin_inj hcos hsin
  obtain ⟨k, hk⟩ := Real.Angle.angle_eq_iff_two_pi_dvd_sub.mp this
  exact ⟨k, by linarith [hk]⟩

/-- **Supercell area.**  Applying the integer supercell matrix `M` multiplies the
signed cell area by `det M`; with `|det M|` primitive cells in the supercell this
is the identity behind the reported per-layer atom counts. -/
theorem det_supercell (A M : Matrix (Fin 2) (Fin 2) ℝ) : (A * M).det = M.det * A.det := by
  rw [Matrix.det_mul]; ring

end Cellstine
