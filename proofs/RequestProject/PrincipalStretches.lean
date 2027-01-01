import Mathlib

/-!
# Principal stretches of a commensurate pair, read off the two Gram forms

The CELLSTINE moiré search never forms the deformation that carries one
supercell onto the other: it compares the two supercell **Gram forms**
`P = Xᵀ X` (top) and `Q = Yᵀ Y` (bottom) and reports the two principal
stretches, whose logarithms are the principal (Hencky) strains in the candidate
table.  Those stretches are the square roots of the eigenvalues of the pencil
`det (Q - μ P) = 0`, that is of

`det P · μ² - T · μ + det Q = 0`,  with  `T = p22 q11 - 2 p12 q12 + p11 q22`.

Writing `μ± = λ±²` for the two roots gives the pair of relations the
implementation in `moire/search/gram_pairs.py` uses,

`λ₊² + λ₋² = T / det P`  and  `λ₊ λ₋ = sqrt (det Q / det P)`,

so that

`(λ₊ + λ₋)² = T / det P + 2 sqrt (det Q / det P)` and
`(λ₊ - λ₋)² = T / det P - 2 sqrt (det Q / det P)`.

The second of these is the delicate one.  Both of its terms agree to the last
digit exactly when the match is isotropic — the case of every aligned
commensurate cell — so evaluating it as written loses half of the available
digits and reports a spurious anisotropy.  The implementation therefore
evaluates its numerator as `stretchDiscriminant` below, which is the same
polynomial rearranged so that *each of its factors* vanishes identically on an
isotropic pair rather than by cancellation.

## Main results

* `Cellstine.det_pencil_sub_smul` — the pencil polynomial really is
  `det P · μ² - T · μ + det Q`, so `T` and the two determinants are the only
  data the stretches depend on.
* `Cellstine.stretchDiscriminant_eq` — the rearranged numerator is equal, as a
  polynomial identity, to the discriminant `T² - 4 det P det Q`.
* `Cellstine.stretchDiscriminant_isotropic_factors`,
  `Cellstine.stretchDiscriminant_isotropic` — on a proportional pair `Q = c P`
  every factor of the rearranged form is *identically* zero, which is what makes
  it accurate there.
* `Cellstine.stretchDiscriminant_nonneg` — for a positive definite `P` and any
  symmetric `Q` the discriminant is nonnegative, by an explicit sum-of-squares
  identity: the stretches are always real, and the square roots the search takes
  are never square roots of a negative number.
* `Cellstine.pencilTrace_pos` — two positive definite forms have a positive `T`.
* `Cellstine.stretchDifference_sq_eq` — the rearrangement the implementation
  divides by is exact: `T - 2 sqrt (det P det Q)` equals
  `(T² - 4 det P det Q) / (T + 2 sqrt (det P det Q))`.
* `Cellstine.stretch_sq_add_sq`, `Cellstine.stretch_mul`,
  `Cellstine.stretch_nonneg` — the two numbers the implementation returns are
  the principal stretches: their squares are the roots of the pencil.
-/

namespace Cellstine

open scoped Real

/-- Determinant of the symmetric form `!![a, b; b, c]`. -/
def symDet (a b c : ℝ) : ℝ := a * c - b * b

/-- `T = tr (adj P · Q)`, the linear coefficient of the pencil polynomial. -/
def pencilTrace (p11 p12 p22 q11 q12 q22 : ℝ) : ℝ :=
  p22 * q11 - 2 * p12 * q12 + p11 * q22

/-- The discriminant of the pencil, in the form the search evaluates.

Each of the three brackets is a *cross difference* of the two forms, so each
vanishes identically when `Q` is a multiple of `P`. -/
def stretchDiscriminant (p11 p12 p22 q11 q12 q22 : ℝ) : ℝ :=
  (p22 * q11 - p11 * q22) ^ 2
    + 4 * (p22 * q12 - p12 * q22) * (p11 * q12 - p12 * q11)

/-- The pencil polynomial of two symmetric two by two forms. -/
theorem det_pencil_sub_smul (p11 p12 p22 q11 q12 q22 mu : ℝ) :
    (!![q11, q12; q12, q22] - mu • !![p11, p12; p12, p22]).det
      = symDet p11 p12 p22 * mu ^ 2 - pencilTrace p11 p12 p22 q11 q12 q22 * mu
        + symDet q11 q12 q22 := by
  simp [Matrix.det_fin_two, symDet, pencilTrace]
  ring

/-- The rearranged numerator *is* the discriminant `T² - 4 det P det Q`. -/
theorem stretchDiscriminant_eq (p11 p12 p22 q11 q12 q22 : ℝ) :
    stretchDiscriminant p11 p12 p22 q11 q12 q22
      = pencilTrace p11 p12 p22 q11 q12 q22 ^ 2
        - 4 * symDet p11 p12 p22 * symDet q11 q12 q22 := by
  simp only [stretchDiscriminant, pencilTrace, symDet]
  ring

/-- On a proportional pair every bracket of the rearranged discriminant is zero.

This is the statement behind the numerical behaviour: an isotropic match is
recognised term by term, with no subtraction of two nearly equal large numbers,
so the reported anisotropy of an isotropic match is exactly zero. -/
theorem stretchDiscriminant_isotropic_factors (p11 p12 p22 c : ℝ) :
    p22 * (c * p11) - p11 * (c * p22) = 0
      ∧ p22 * (c * p12) - p12 * (c * p22) = 0
      ∧ p11 * (c * p12) - p12 * (c * p11) = 0 := by
  refine ⟨by ring, by ring, by ring⟩

/-- A proportional pair of Gram forms has vanishing discriminant: it is isotropic. -/
theorem stretchDiscriminant_isotropic (p11 p12 p22 c : ℝ) :
    stretchDiscriminant p11 p12 p22 (c * p11) (c * p12) (c * p22) = 0 := by
  simp only [stretchDiscriminant]
  ring

/-- The sum-of-squares certificate for the discriminant.

Multiplying by `p11²` completes the square in `q22`, and the remainder is
`4 det P` times a square. -/
theorem sq_mul_stretchDiscriminant (p11 p12 p22 q11 q12 q22 : ℝ) :
    p11 ^ 2 * stretchDiscriminant p11 p12 p22 q11 q12 q22
      = (p11 ^ 2 * q22 - (p11 * p22 * q11 + 2 * p11 * p12 * q12 - 2 * p12 ^ 2 * q11)) ^ 2
        + 4 * symDet p11 p12 p22 * (p12 * q11 - p11 * q12) ^ 2 := by
  simp only [stretchDiscriminant, symDet]
  ring

/-- For a positive definite `P` the two principal stretches are real. -/
theorem stretchDiscriminant_nonneg {p11 p12 p22 : ℝ} (hp11 : 0 < p11)
    (hdet : 0 < symDet p11 p12 p22) (q11 q12 q22 : ℝ) :
    0 ≤ stretchDiscriminant p11 p12 p22 q11 q12 q22 := by
  have hsq : 0 < p11 ^ 2 := by positivity
  have key := sq_mul_stretchDiscriminant p11 p12 p22 q11 q12 q22
  nlinarith [sq_nonneg (p11 ^ 2 * q22 - (p11 * p22 * q11 + 2 * p11 * p12 * q12 - 2 * p12 ^ 2 * q11)),
    sq_nonneg (p12 * q11 - p11 * q12), mul_nonneg hdet.le (sq_nonneg (p12 * q11 - p11 * q12))]

/-- Two positive definite forms have a positive pencil trace.

The certificate is the identity
`p11 q11 T = q11² det P + (q11 p12 - p11 q12)² + p11² det Q`,
which also shows that `T` is positive as soon as one of the two forms is
definite and the other is merely semidefinite and nonzero. -/
theorem pencilTrace_pos {p11 p12 p22 q11 q12 q22 : ℝ} (hp11 : 0 < p11)
    (hpdet : 0 < symDet p11 p12 p22) (hq11 : 0 < q11) (hqdet : 0 ≤ symDet q11 q12 q22) :
    0 < pencilTrace p11 p12 p22 q11 q12 q22 := by
  simp only [symDet] at hpdet hqdet
  have key : p11 * q11 * pencilTrace p11 p12 p22 q11 q12 q22
      = q11 ^ 2 * (p11 * p22 - p12 * p12) + (q11 * p12 - p11 * q12) ^ 2
        + p11 ^ 2 * (q11 * q22 - q12 * q12) := by
    simp only [pencilTrace]; ring
  have hleft : 0 < p11 * q11 := mul_pos hp11 hq11
  have hright : 0 < q11 ^ 2 * (p11 * p22 - p12 * p12) + (q11 * p12 - p11 * q12) ^ 2
      + p11 ^ 2 * (q11 * q22 - q12 * q12) := by
    have h₁ : 0 < q11 ^ 2 * (p11 * p22 - p12 * p12) := by positivity
    have h₂ : (0 : ℝ) ≤ (q11 * p12 - p11 * q12) ^ 2 := sq_nonneg _
    have h₃ : 0 ≤ p11 ^ 2 * (q11 * q22 - q12 * q12) := by positivity
    linarith
  nlinarith [key, hleft, hright]

section Stretches

variable {P Q T : ℝ}

/-- The rearrangement the search divides by, stated exactly.

Both sides are `(λ₊ - λ₋)² · det P`.  The right-hand side is the one the
implementation evaluates, because its numerator is the discriminant, which is
computed without cancellation. -/
theorem stretchDifference_sq_eq (hP : 0 < P) (hQ : 0 ≤ Q) (hT : 0 < T) :
    T - 2 * Real.sqrt (P * Q) = (T ^ 2 - 4 * P * Q) / (T + 2 * Real.sqrt (P * Q)) := by
  have hroot : 0 ≤ Real.sqrt (P * Q) := Real.sqrt_nonneg _
  have hpos : 0 < T + 2 * Real.sqrt (P * Q) := by linarith
  have hsq : Real.sqrt (P * Q) ^ 2 = P * Q := Real.sq_sqrt (by positivity)
  field_simp
  nlinarith [hsq]

/-- The two numbers the search returns square to the roots of the pencil: their
squares add up to `T / det P`. -/
theorem stretch_sq_add_sq (hP : 0 < P) (hQ : 0 ≤ Q) (hT : 0 < T)
    (hdisc : 0 ≤ T ^ 2 - 4 * P * Q) :
    ((Real.sqrt (T / P + 2 * Real.sqrt (P * Q) / P)
        + Real.sqrt ((T ^ 2 - 4 * P * Q) / (P * (T + 2 * Real.sqrt (P * Q))))) / 2) ^ 2
      + ((Real.sqrt (T / P + 2 * Real.sqrt (P * Q) / P)
        - Real.sqrt ((T ^ 2 - 4 * P * Q) / (P * (T + 2 * Real.sqrt (P * Q))))) / 2) ^ 2
      = T / P := by
  have hroot : 0 ≤ Real.sqrt (P * Q) := Real.sqrt_nonneg _
  have hpos : 0 < T + 2 * Real.sqrt (P * Q) := by linarith
  have hsum : Real.sqrt (T / P + 2 * Real.sqrt (P * Q) / P) ^ 2
      = T / P + 2 * Real.sqrt (P * Q) / P := by
    refine Real.sq_sqrt ?_
    have : 0 ≤ T / P := by positivity
    have : 0 ≤ 2 * Real.sqrt (P * Q) / P := by positivity
    positivity
  have hdiff : Real.sqrt ((T ^ 2 - 4 * P * Q) / (P * (T + 2 * Real.sqrt (P * Q)))) ^ 2
      = (T ^ 2 - 4 * P * Q) / (P * (T + 2 * Real.sqrt (P * Q))) := by
    refine Real.sq_sqrt ?_
    have hden : 0 < P * (T + 2 * Real.sqrt (P * Q)) := by positivity
    exact div_nonneg hdisc hden.le
  have hrewrite : (T ^ 2 - 4 * P * Q) / (P * (T + 2 * Real.sqrt (P * Q)))
      = (T - 2 * Real.sqrt (P * Q)) / P := by
    rw [stretchDifference_sq_eq hP hQ hT]
    field_simp
  have expand : ∀ s d : ℝ, ((s + d) / 2) ^ 2 + ((s - d) / 2) ^ 2 = (s ^ 2 + d ^ 2) / 2 := by
    intro s d; ring
  rw [expand, hsum, hdiff, hrewrite]
  field_simp
  ring

/-- The product of the two returned numbers is `sqrt (det Q / det P)`: together
with `stretch_sq_add_sq` this identifies them as the principal stretches. -/
theorem stretch_mul (hP : 0 < P) (hQ : 0 ≤ Q) (hT : 0 < T)
    (hdisc : 0 ≤ T ^ 2 - 4 * P * Q) :
    ((Real.sqrt (T / P + 2 * Real.sqrt (P * Q) / P)
        + Real.sqrt ((T ^ 2 - 4 * P * Q) / (P * (T + 2 * Real.sqrt (P * Q))))) / 2)
      * ((Real.sqrt (T / P + 2 * Real.sqrt (P * Q) / P)
        - Real.sqrt ((T ^ 2 - 4 * P * Q) / (P * (T + 2 * Real.sqrt (P * Q))))) / 2)
      = Real.sqrt (P * Q) / P := by
  have hroot : 0 ≤ Real.sqrt (P * Q) := Real.sqrt_nonneg _
  have hpos : 0 < T + 2 * Real.sqrt (P * Q) := by linarith
  have hsum : Real.sqrt (T / P + 2 * Real.sqrt (P * Q) / P) ^ 2
      = T / P + 2 * Real.sqrt (P * Q) / P := by
    refine Real.sq_sqrt ?_
    have h₁ : 0 ≤ T / P := by positivity
    have h₂ : 0 ≤ 2 * Real.sqrt (P * Q) / P := by positivity
    linarith
  have hdiff : Real.sqrt ((T ^ 2 - 4 * P * Q) / (P * (T + 2 * Real.sqrt (P * Q)))) ^ 2
      = (T - 2 * Real.sqrt (P * Q)) / P := by
    have : (T ^ 2 - 4 * P * Q) / (P * (T + 2 * Real.sqrt (P * Q)))
        = (T - 2 * Real.sqrt (P * Q)) / P := by
      rw [stretchDifference_sq_eq hP hQ hT]; field_simp
    rw [this]
    refine Real.sq_sqrt ?_
    have hnum : 0 ≤ T - 2 * Real.sqrt (P * Q) := by
      have hsq : Real.sqrt (P * Q) ^ 2 = P * Q := Real.sq_sqrt (by positivity)
      nlinarith [Real.sqrt_nonneg (P * Q)]
    positivity
  have expand : ∀ s d : ℝ, ((s + d) / 2) * ((s - d) / 2) = (s ^ 2 - d ^ 2) / 4 := by
    intro s d; ring
  rw [expand, hsum, hdiff]
  field_simp
  ring

/-- The smaller of the two returned numbers is nonnegative, so both really are
stretches: the difference of the two square roots never overshoots their sum. -/
theorem stretch_nonneg (hP : 0 < P) (hQ : 0 ≤ Q) (hT : 0 < T) :
    0 ≤ (Real.sqrt (T / P + 2 * Real.sqrt (P * Q) / P)
      - Real.sqrt ((T ^ 2 - 4 * P * Q) / (P * (T + 2 * Real.sqrt (P * Q))))) / 2 := by
  have hroot : 0 ≤ Real.sqrt (P * Q) := Real.sqrt_nonneg _
  have hpos : 0 < T + 2 * Real.sqrt (P * Q) := by linarith
  have hrewrite : (T ^ 2 - 4 * P * Q) / (P * (T + 2 * Real.sqrt (P * Q)))
      = (T - 2 * Real.sqrt (P * Q)) / P := by
    rw [stretchDifference_sq_eq hP hQ hT]
    field_simp
  have hle : (T - 2 * Real.sqrt (P * Q)) / P ≤ T / P + 2 * Real.sqrt (P * Q) / P := by
    rw [← add_div, div_le_div_iff_of_pos_right hP]
    linarith
  have := Real.sqrt_le_sqrt hle
  rw [hrewrite]
  linarith

end Stretches

end Cellstine
