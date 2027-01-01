import Mathlib
import RequestProject.GramCommensuration
import RequestProject.Rotation2D

/-!
# Matched lattice vectors have nearly equal angles

Since version 3.2.0 the bilayer search combines *matches*: a top lattice vector `v`, a bottom
lattice vector `w`, and the angle that turns `v` onto `w` (`moire/search/gram_matches.py`).
It sorts the matches by angle and combines only those whose angles differ by at most
`2 asin ((k - 1) / (k + 1))`, with `k` the ratio of the largest to the smallest stretch the
strain budgets allow.  This file proves that no cell within the budgets is lost that way.

A real linear map of the plane is `z ↦ α z + β z̄` in complex notation.  Its two stretches are
`‖α‖ + ‖β‖` and `‖α‖ - ‖β‖`, and its rotation is the argument of `α`: that is the twist.

## Main results

* `Cellstine.symmetric_rotation_neg_twist_mul`, `Cellstine.trace_rotation_neg_twist_mul_pos` —
  turning back by `Cellstine.twist F` leaves a symmetric matrix of positive trace, so `twist`
  is the rotation of the polar decomposition.
* `Cellstine.norm_matchAngle_sub_twist_le` — every match angle is within
  `asin ((k - 1) / (k + 1))` of the twist.
* `Cellstine.norm_matchAngle_sub_le` — two matches of one accepted cell differ by at most twice
  that.
* `Cellstine.lower_mul_det_le`, `Cellstine.det_le_upper_mul` — the areas of the two cells
  agree within the same band.
* `Cellstine.exists_shifted_near` — cutting the circle of angles at a half turn and repeating
  the matches next to it on the other side separates no such pair.
* `Cellstine.gap_le_of_sub_le` — neither does cutting the sorted angles at wider gaps.
-/

namespace Cellstine

open Matrix ComplexConjugate

/-- A Cartesian vector of the plane as a complex number. -/
def plane (p : Fin 2 → ℝ) : ℂ := ⟨p 0, p 1⟩

/-- The angle that turns `p` onto `q`. -/
noncomputable def matchAngle (p q : Fin 2 → ℝ) : Real.Angle := ((plane q / plane p).arg : ℝ)

/-- The part of `F` that commutes with rotations. -/
noncomputable def conformalPart (F : Matrix (Fin 2) (Fin 2) ℝ) : ℂ :=
  ⟨(F 0 0 + F 1 1) / 2, (F 1 0 - F 0 1) / 2⟩

/-- The part of `F` that reverses rotations. -/
noncomputable def anticonformalPart (F : Matrix (Fin 2) (Fin 2) ℝ) : ℂ :=
  ⟨(F 0 0 - F 1 1) / 2, (F 1 0 + F 0 1) / 2⟩

/-- The rotation angle of `F`. -/
noncomputable def twist (F : Matrix (Fin 2) (Fin 2) ℝ) : ℝ := (conformalPart F).arg

/-- The bound on the distance between a match angle and the twist. -/
noncomputable def halfSpread (lo hi : ℝ) : ℝ :=
  Real.arcsin ((√(hi / lo) - 1) / (√(hi / lo) + 1))

theorem plane_eq_zero {p : Fin 2 → ℝ} : plane p = 0 ↔ p = 0 := by
  constructor
  · intro h
    have h0 := congrArg Complex.re h
    have h1 := congrArg Complex.im h
    funext i
    fin_cases i
    · simpa [plane] using h0
    · simpa [plane] using h1
  · rintro rfl
    apply Complex.ext <;> simp [plane]

theorem plane_mulVec (F : Matrix (Fin 2) (Fin 2) ℝ) (p : Fin 2 → ℝ) :
    plane (F *ᵥ p) = conformalPart F * plane p + anticonformalPart F * conj (plane p) := by
  apply Complex.ext <;>
    simp [plane, conformalPart, anticonformalPart, Matrix.mulVec, dotProduct,
      Fin.sum_univ_two] <;> ring

theorem gramForm_eq_norm_sq (X : Matrix (Fin 2) (Fin 2) ℝ) (x : Fin 2 → ℝ) :
    gramForm X x = ‖plane (X *ᵥ x)‖ ^ 2 := by
  rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply, gramForm, dotProduct,
    Fin.sum_univ_two]
  rfl

theorem det_eq_norm_sq_sub (F : Matrix (Fin 2) (Fin 2) ℝ) :
    F.det = ‖conformalPart F‖ ^ 2 - ‖anticonformalPart F‖ ^ 2 := by
  rw [← Complex.normSq_eq_norm_sq, ← Complex.normSq_eq_norm_sq, Complex.normSq_apply,
    Complex.normSq_apply, Matrix.det_fin_two]
  simp only [conformalPart, anticonformalPart]
  ring

/-! ### The twist is the rotation of the polar decomposition -/

theorem conformalPart_re (F : Matrix (Fin 2) (Fin 2) ℝ) :
    ‖conformalPart F‖ * Real.cos (twist F) = (F 0 0 + F 1 1) / 2 :=
  Complex.norm_mul_cos_arg _

theorem conformalPart_im (F : Matrix (Fin 2) (Fin 2) ℝ) :
    ‖conformalPart F‖ * Real.sin (twist F) = (F 1 0 - F 0 1) / 2 :=
  Complex.norm_mul_sin_arg _

theorem symmetric_rotation_neg_twist_mul (F : Matrix (Fin 2) (Fin 2) ℝ) :
    (rotation (-twist F) * F)ᵀ = rotation (-twist F) * F := by
  have hc := conformalPart_re F
  have hs := conformalPart_im F
  have key : Real.cos (twist F) * (F 1 0 - F 0 1) = Real.sin (twist F) * (F 0 0 + F 1 1) := by
    linear_combination 2 * Real.sin (twist F) * hc - 2 * Real.cos (twist F) * hs
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [rotation, Matrix.vecMul, dotProduct, Fin.sum_univ_two] <;> linarith

theorem trace_rotation_neg_twist_mul_pos {F : Matrix (Fin 2) (Fin 2) ℝ} (hF : 0 < F.det) :
    0 < (rotation (-twist F) * F).trace := by
  have hc := conformalPart_re F
  have hs := conformalPart_im F
  have hpos : 0 < ‖conformalPart F‖ := by
    rw [det_eq_norm_sq_sub] at hF
    by_contra h
    have h0 : ‖conformalPart F‖ = 0 := le_antisymm (not_lt.1 h) (norm_nonneg _)
    rw [h0] at hF
    nlinarith [sq_nonneg ‖anticonformalPart F‖]
  have htrace : (rotation (-twist F) * F).trace = 2 * ‖conformalPart F‖ := by
    simp [Matrix.trace, rotation, Matrix.vecMul, dotProduct, Fin.sum_univ_two]
    linear_combination (-2 * Real.cos (twist F)) * hc - 2 * Real.sin (twist F) * hs
      + 2 * ‖conformalPart F‖ * Real.sin_sq_add_cos_sq (twist F)
  rw [htrace]
  positivity

/-! ### The two stretches -/

/-- The directions in which `z ↦ α z + β z̄` stretches most and least. -/
theorem exists_stretch_directions (α β : ℂ) :
    ∃ z z' : ℂ, ‖z‖ = 1 ∧ ‖z'‖ = 1 ∧ ‖α * z + β * conj z‖ = ‖α‖ + ‖β‖ ∧
      ‖α * z' + β * conj z'‖ = |‖α‖ - ‖β‖| := by
  set a := α.arg
  set b := β.arg
  have hα : (‖α‖ : ℂ) * Complex.exp (a * Complex.I) = α := Complex.norm_mul_exp_arg_mul_I α
  have hβ : (‖β‖ : ℂ) * Complex.exp (b * Complex.I) = β := Complex.norm_mul_exp_arg_mul_I β
  set t : ℝ := (b - a) / 2 with ht
  have hz : conj (Complex.exp (t * Complex.I)) = Complex.exp (-(t * Complex.I)) := by
    rw [← Complex.exp_conj]
    simp
  have h1 : α * Complex.exp (t * Complex.I)
      = ‖α‖ * Complex.exp (((a + b) / 2 : ℝ) * Complex.I) := by
    rw [← hα, mul_assoc, ← Complex.exp_add]
    simp only [norm_mul, Complex.norm_real, norm_norm, Complex.norm_exp_ofReal_mul_I, mul_one]
    congr 2
    rw [ht]; push_cast; ring
  have h2 : β * conj (Complex.exp (t * Complex.I))
      = ‖β‖ * Complex.exp (((a + b) / 2 : ℝ) * Complex.I) := by
    rw [hz, ← hβ, mul_assoc, ← Complex.exp_add]
    simp only [norm_mul, Complex.norm_real, norm_norm, Complex.norm_exp_ofReal_mul_I, mul_one]
    congr 2
    rw [ht]; push_cast; ring
  refine ⟨Complex.exp (t * Complex.I), Complex.I * Complex.exp (t * Complex.I),
    Complex.norm_exp_ofReal_mul_I t, ?_, ?_, ?_⟩
  · rw [norm_mul, Complex.norm_I, Complex.norm_exp_ofReal_mul_I, one_mul]
  · rw [h1, h2, ← add_mul, norm_mul, Complex.norm_exp_ofReal_mul_I, mul_one, ← Complex.ofReal_add,
      Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  · have : α * (Complex.I * Complex.exp (t * Complex.I))
        + β * conj (Complex.I * Complex.exp (t * Complex.I))
        = Complex.I * (((‖α‖ - ‖β‖ : ℝ) : ℂ) * Complex.exp (((a + b) / 2 : ℝ) * Complex.I)) := by
      rw [map_mul, Complex.conj_I]
      push_cast at h1 h2 ⊢
      linear_combination Complex.I * h1 - Complex.I * h2
    rw [this, norm_mul, Complex.norm_I, one_mul, norm_mul, Complex.norm_exp_ofReal_mul_I, mul_one,
      Complex.norm_real, Real.norm_eq_abs]

/-- The Löwner band, written for the map that carries the top cell onto the bottom one. -/
def InBand (F : Matrix (Fin 2) (Fin 2) ℝ) (lo hi : ℝ) : Prop :=
  ∀ p, lo * ‖plane p‖ ^ 2 ≤ ‖plane (F *ᵥ p)‖ ^ 2 ∧ ‖plane (F *ᵥ p)‖ ^ 2 ≤ hi * ‖plane p‖ ^ 2

theorem plane_surjective (z : ℂ) : ∃ p, plane p = z := ⟨![z.re, z.im], by
  apply Complex.ext <;> simp [plane]⟩

theorem stretch_bounds {F : Matrix (Fin 2) (Fin 2) ℝ} {lo hi : ℝ} (hF : 0 < F.det)
    (h : InBand F lo hi) :
    ‖anticonformalPart F‖ < ‖conformalPart F‖ ∧
      √lo ≤ ‖conformalPart F‖ - ‖anticonformalPart F‖ ∧
      ‖conformalPart F‖ + ‖anticonformalPart F‖ ≤ √hi := by
  have hlt : ‖anticonformalPart F‖ < ‖conformalPart F‖ := by
    rw [det_eq_norm_sq_sub] at hF
    exact lt_of_pow_lt_pow_left₀ 2 (norm_nonneg _) (by linarith)
  obtain ⟨z, z', hz, hz', hbig, hsmall⟩ :=
    exists_stretch_directions (conformalPart F) (anticonformalPart F)
  obtain ⟨p, rfl⟩ := plane_surjective z
  obtain ⟨p', rfl⟩ := plane_surjective z'
  refine ⟨hlt, ?_, ?_⟩
  · have := (h p').1
    rw [plane_mulVec, hsmall, hz', one_pow, mul_one, sq_abs] at this
    exact Real.sqrt_le_iff.2 ⟨by linarith, this⟩
  · have := (h p).2
    rw [plane_mulVec, hbig, hz, one_pow, mul_one] at this
    exact Real.le_sqrt_of_sq_le this

/-! ### Angles -/

/-- A number within `r < 1` of `1` has an argument of at most `asin r`. -/
theorem abs_arg_one_add_le {w : ℂ} {r : ℝ} (hw : ‖w‖ ≤ r) (hr : r < 1) :
    |(1 + w).arg| ≤ Real.arcsin r := by
  have hr0 : 0 ≤ r := (norm_nonneg w).trans hw
  have hsq : w.re ^ 2 + w.im ^ 2 ≤ r ^ 2 := by
    have h1 : ‖w‖ ^ 2 = w.re ^ 2 + w.im ^ 2 := by
      rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply]; ring
    rw [← h1]
    exact pow_le_pow_left₀ (norm_nonneg _) hw 2
  have hre : 0 < (1 + w).re := by
    have : |w.re| ≤ r := (Complex.abs_re_le_norm w).trans hw
    have := (abs_le.1 this).1
    simp only [Complex.add_re, Complex.one_re]
    linarith
  have hne : 1 + w ≠ 0 := fun h => by rw [h] at hre; simp at hre
  have hpos : 0 < ‖1 + w‖ := norm_pos_iff.2 hne
  have hhalf : |(1 + w).arg| ≤ Real.pi / 2 :=
    Complex.abs_arg_le_pi_div_two_iff.2 hre.le
  have hnorm : ‖1 + w‖ ^ 2 = (1 + w.re) ^ 2 + w.im ^ 2 := by
    rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply]
    simp only [Complex.add_re, Complex.one_re, Complex.add_im, Complex.one_im, zero_add]
    ring
  have him : |w.im| ≤ r * ‖1 + w‖ := by
    refine abs_le_of_sq_le_sq ?_ (by positivity)
    rw [mul_pow, hnorm]
    nlinarith [sq_nonneg (w.re + r ^ 2), mul_le_mul_of_nonneg_left hsq
      (by nlinarith : (0 : ℝ) ≤ 1 - r ^ 2)]
  have hsin : |Real.sin (1 + w).arg| ≤ r := by
    rw [Complex.sin_arg, abs_div, abs_of_pos hpos, div_le_iff₀ hpos]
    simpa using him
  rw [abs_le] at hhalf hsin ⊢
  constructor
  · rw [← Real.arcsin_neg]
    exact (Real.arcsin_le_iff_le_sin ⟨by linarith, by linarith⟩ ⟨hhalf.1, hhalf.2⟩).2 hsin.1
  · exact (Real.le_arcsin_iff_sin_le ⟨hhalf.1, hhalf.2⟩ ⟨by linarith, by linarith⟩).2 hsin.2

theorem norm_coe_angle_le (x : ℝ) : ‖(x : Real.Angle)‖ ≤ |x| :=
  QuotientAddGroup.norm_mk_le_norm

theorem stretch_ratio_bound {a b lo hi : ℝ} (hlo : 0 < lo) (hb : 0 ≤ b) (hab : b < a)
    (h1 : √lo ≤ a - b) (h2 : a + b ≤ √hi) :
    b / a ≤ (√(hi / lo) - 1) / (√(hi / lo) + 1) ∧
      (√(hi / lo) - 1) / (√(hi / lo) + 1) < 1 := by
  have ha : 0 < a := lt_of_le_of_lt hb hab
  have hs : 0 < √lo := Real.sqrt_pos.2 hlo
  have hk : 0 ≤ √(hi / lo) := Real.sqrt_nonneg _
  have hprod : √(hi / lo) * √lo = √hi := by
    rw [Real.sqrt_div' _ hlo.le, div_mul_cancel₀ _ hs.ne']
  constructor
  · rw [div_le_div_iff₀ ha (by linarith)]
    have := mul_le_mul_of_nonneg_left h1 hk
    nlinarith
  · rw [div_lt_one (by linarith)]
    linarith

/-- Every match of a deformation within the band turns by nearly the twist. -/
theorem norm_matchAngle_sub_twist_le {F : Matrix (Fin 2) (Fin 2) ℝ} {lo hi : ℝ} (hlo : 0 < lo)
    (hF : 0 < F.det) (h : InBand F lo hi) {p : Fin 2 → ℝ} (hp : p ≠ 0) :
    ‖matchAngle p (F *ᵥ p) - (twist F : Real.Angle)‖ ≤ halfSpread lo hi := by
  obtain ⟨hlt, h1, h2⟩ := stretch_bounds hF h
  obtain ⟨hr, hr1⟩ := stretch_ratio_bound hlo (norm_nonneg _) hlt h1 h2
  set α := conformalPart F
  set β := anticonformalPart F
  have hz : plane p ≠ 0 := fun h0 => hp (plane_eq_zero.1 h0)
  have hα : α ≠ 0 := norm_pos_iff.1 (lt_of_le_of_lt (norm_nonneg _) hlt)
  set w : ℂ := β / α * (conj (plane p) / plane p)
  have hw : ‖w‖ ≤ (√(hi / lo) - 1) / (√(hi / lo) + 1) := by
    have : ‖w‖ = ‖β‖ / ‖α‖ := by
      simp only [w, norm_mul, norm_div, RCLike.norm_conj]
      rw [div_self (norm_ne_zero_iff.2 hz), mul_one]
    rw [this]
    exact hr
  have hne : 1 + w ≠ 0 := fun h0 => by
    have : w = -1 := by linear_combination h0
    rw [this, norm_neg, norm_one] at hw
    linarith
  have hquot : plane (F *ᵥ p) / plane p = α * (1 + w) := by
    rw [plane_mulVec]
    simp only [w]
    field_simp
    simp only [α, β]
    ring
  rw [matchAngle, hquot, Complex.arg_mul_coe_angle hα hne]
  have : ((α.arg : ℝ) : Real.Angle) + ((1 + w).arg : ℝ) - (twist F : Real.Angle)
      = ((1 + w).arg : ℝ) := by
    simp only [twist, α]
    abel
  rw [this]
  exact (norm_coe_angle_le _).trans (abs_arg_one_add_le hw hr1)

/-- **Two matches of one accepted cell have nearly equal angles.** -/
theorem norm_matchAngle_sub_le {F : Matrix (Fin 2) (Fin 2) ℝ} {lo hi : ℝ} (hlo : 0 < lo)
    (hF : 0 < F.det) (h : InBand F lo hi) {p q : Fin 2 → ℝ} (hp : p ≠ 0) (hq : q ≠ 0) :
    ‖matchAngle p (F *ᵥ p) - matchAngle q (F *ᵥ q)‖ ≤ 2 * halfSpread lo hi := by
  have h1 := norm_matchAngle_sub_twist_le hlo hF h hp
  have h2 := norm_matchAngle_sub_twist_le hlo hF h hq
  calc _ = ‖(matchAngle p (F *ᵥ p) - (twist F : Real.Angle))
        - (matchAngle q (F *ᵥ q) - (twist F : Real.Angle))‖ := by congr 1; abel
    _ ≤ _ := (norm_sub_le _ _).trans (by linarith)

/-! ### In terms of the two supercell bases -/

/-- The test that accepts a pair of supercells with Cartesian bases `X` and `Y`. -/
def Accepted (X Y : Matrix (Fin 2) (Fin 2) ℝ) (lo hi : ℝ) : Prop :=
  ∀ x, lo * gramForm X x ≤ gramForm Y x ∧ gramForm Y x ≤ hi * gramForm X x

theorem inBand_of_accepted {X Y : Matrix (Fin 2) (Fin 2) ℝ} {lo hi : ℝ} (hX : X.det ≠ 0)
    (h : Accepted X Y lo hi) : InBand (Y * X⁻¹) lo hi := by
  intro p
  have hu : IsUnit X.det := isUnit_iff_ne_zero.2 hX
  have h1 : X *ᵥ (X⁻¹ *ᵥ p) = p := by
    rw [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hu, Matrix.one_mulVec]
  have h2 : Y *ᵥ (X⁻¹ *ᵥ p) = (Y * X⁻¹) *ᵥ p := Matrix.mulVec_mulVec _ _ _
  have := h (X⁻¹ *ᵥ p)
  rwa [gramForm_eq_norm_sq, gramForm_eq_norm_sq, h1, h2] at this

theorem det_deformation_pos {X Y : Matrix (Fin 2) (Fin 2) ℝ} (hX : 0 < X.det) (hY : 0 < Y.det) :
    0 < (Y * X⁻¹).det := by
  rw [Matrix.det_mul, Matrix.det_nonsing_inv, Ring.inverse_eq_inv']
  positivity

/-- Both edges of an accepted cell — indeed any two of its lattice vectors — are matches whose
angles differ by at most the spread the search allows. -/
theorem norm_matchAngle_cell_le {X Y : Matrix (Fin 2) (Fin 2) ℝ} {lo hi : ℝ} (hlo : 0 < lo)
    (hX : 0 < X.det) (hY : 0 < Y.det) (h : Accepted X Y lo hi) {x y : Fin 2 → ℝ}
    (hx : x ≠ 0) (hy : y ≠ 0) :
    ‖matchAngle (X *ᵥ x) (Y *ᵥ x) - matchAngle (X *ᵥ y) (Y *ᵥ y)‖ ≤ 2 * halfSpread lo hi := by
  have hu : IsUnit X.det := isUnit_iff_ne_zero.2 hX.ne'
  have hmap : ∀ v, (Y * X⁻¹) *ᵥ (X *ᵥ v) = Y *ᵥ v := fun v => by
    rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, Matrix.nonsing_inv_mul _ hu, Matrix.mul_one]
  have hne : ∀ v, v ≠ 0 → X *ᵥ v ≠ 0 := fun v hv h0 => hv <| by
    have := congrArg (fun u => X⁻¹ *ᵥ u) h0
    simpa [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul _ hu] using this
  have := norm_matchAngle_sub_le hlo (det_deformation_pos hX hY)
    (inBand_of_accepted hX.ne' h) (hne x hx) (hne y hy)
  rwa [hmap, hmap] at this

theorem lower_mul_det_le {X Y : Matrix (Fin 2) (Fin 2) ℝ} {lo hi : ℝ} (hlo : 0 < lo)
    (hX : 0 < X.det) (hY : 0 < Y.det) (h : Accepted X Y lo hi) : lo * X.det ≤ Y.det := by
  have hF := det_deformation_pos hX hY
  obtain ⟨hlt, h1, -⟩ := stretch_bounds hF (inBand_of_accepted hX.ne' h)
  have hdet : Y.det = (Y * X⁻¹).det * X.det := by
    rw [← Matrix.det_mul, Matrix.mul_assoc,
      Matrix.nonsing_inv_mul _ (isUnit_iff_ne_zero.2 hX.ne'), Matrix.mul_one]
  rw [hdet]
  refine mul_le_mul_of_nonneg_right ?_ hX.le
  rw [det_eq_norm_sq_sub]
  nlinarith [Real.sq_sqrt hlo.le, Real.sqrt_nonneg lo, norm_nonneg (anticonformalPart (Y * X⁻¹))]

theorem det_le_upper_mul {X Y : Matrix (Fin 2) (Fin 2) ℝ} {lo hi : ℝ} (hhi : 0 ≤ hi)
    (hX : 0 < X.det) (hY : 0 < Y.det) (h : Accepted X Y lo hi) : Y.det ≤ hi * X.det := by
  have hF := det_deformation_pos hX hY
  obtain ⟨hlt, -, h2⟩ := stretch_bounds hF (inBand_of_accepted hX.ne' h)
  have hdet : Y.det = (Y * X⁻¹).det * X.det := by
    rw [← Matrix.det_mul, Matrix.mul_assoc,
      Matrix.nonsing_inv_mul _ (isUnit_iff_ne_zero.2 hX.ne'), Matrix.mul_one]
  rw [hdet]
  refine mul_le_mul_of_nonneg_right ?_ hX.le
  rw [det_eq_norm_sq_sub]
  nlinarith [Real.sq_sqrt hhi, Real.sqrt_nonneg hi, norm_nonneg (anticonformalPart (Y * X⁻¹)),
    norm_nonneg (conformalPart (Y * X⁻¹))]

/-! ### Sorting and cutting the angles -/

/-- The distance of two angles is their difference after some number of whole turns. -/
theorem exists_turns (x : ℝ) : ∃ n : ℤ, ‖(x : Real.Angle)‖ = |x - n * (2 * Real.pi)| :=
  ⟨round ((2 * Real.pi)⁻¹ * x), AddCircle.norm_eq (2 * Real.pi)⟩

/-- Angles are kept in `[-π, π]`.  Two that are close on the circle are close as numbers, or
become so when one next to a half turn is repeated a whole turn away. -/
theorem exists_shifted_near {a b δ : ℝ} (ha : |a| ≤ Real.pi) (hb : |b| ≤ Real.pi)
    (hδ : δ < 2 * Real.pi) (h : ‖(a : Real.Angle) - (b : Real.Angle)‖ ≤ δ) :
    |a - b| ≤ δ ∨ (Real.pi - δ ≤ a ∧ |a - 2 * Real.pi - b| ≤ δ) ∨
      (a ≤ -(Real.pi - δ) ∧ |a + 2 * Real.pi - b| ≤ δ) := by
  rw [← Real.Angle.coe_sub] at h
  obtain ⟨n, hn⟩ := exists_turns (a - b)
  rw [hn] at h
  have hpi := Real.pi_pos
  rw [abs_le] at ha hb h
  have hlow : -2 < n := by
    have : (-2 : ℝ) < n := by
      by_contra hc
      push_neg at hc
      nlinarith
    exact_mod_cast this
  have hhigh : n < 2 := by
    have : (n : ℝ) < 2 := by
      by_contra hc
      push_neg at hc
      nlinarith
    exact_mod_cast this
  have hcases : n = -1 ∨ n = 0 ∨ n = 1 := by omega
  rcases hcases with rfl | rfl | rfl
  · refine Or.inr (Or.inr ⟨?_, abs_le.2 ⟨?_, ?_⟩⟩) <;> push_cast at h <;> linarith
  · refine Or.inl (abs_le.2 ⟨?_, ?_⟩) <;> push_cast at h <;> linarith
  · refine Or.inr (Or.inl ⟨?_, abs_le.2 ⟨?_, ?_⟩⟩) <;> push_cast at h <;> linarith

/-- Between two angles within `δ` of each other there is no gap wider than `δ`, so cutting the
sorted list at wider gaps keeps both in one group. -/
theorem gap_le_of_sub_le {x y s t δ : ℝ} (hxy : |x - y| ≤ δ) (h1 : min x y ≤ s)
    (h2 : t ≤ max x y) : t - s ≤ δ := by
  have : max x y - min x y = |x - y| := max_sub_min_eq_abs' x y
  linarith

end Cellstine
