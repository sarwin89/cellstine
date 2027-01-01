import Mathlib

/-!
# The Niggli cell of a three-dimensional lattice is a short cell

`core.geometry.niggli_reduce` reduces a cell before it is reported, and
`core.symmetry3d.primitive_cell` reduces the primitive cell it builds out of the
centring translations.  The reason a reduction is applied at all is that *any*
basis of the translation lattice has the right volume, while only a short one is
usable for a plane-wave calculation.  This file proves the statement that makes
"short" precise in three dimensions: in a Niggli-reduced cell the first basis
vector is a shortest nonzero lattice vector.

The Gram data is stored the way the Krívý–Gruber reduction stores it,

`A = a·a`, `B = b·b`, `C = c·c`, `ξ = 2 b·c`, `η = 2 a·c`, `ζ = 2 a·b`,

and the reduction conditions are `Cellstine.IsNiggliGram`.  The proof rests on
one algebraic identity.  Writing `β = B - A ≥ 0` and `γ = C - B ≥ 0`, each of the
four quadratics that a sign pattern of `(x, y, z)` can produce splits into

`A · S + β · T + γ · r²`

with `T ≥ 0` and `S` a half-sum of squares of integers, so `S ≥ 1` forces the
value to be at least `A`.  Only the pattern in which all three cross products
work against the sum -- and then only when `|x| = |y| = |z|` -- escapes that
bound, and it is exactly the case the last Krívý–Gruber condition covers.

## Main results

* `Cellstine.IsNiggliGram` — the Niggli (Krívý–Gruber) reduction conditions.
* `Cellstine.niggliValue` — the squared length of `x a + y b + z c`.
* `Cellstine.niggli_first_minimum` — `A` is the squared first minimum.
* `Cellstine.niggli_norm_sq_ge` — the same bound for genuine space vectors.
-/

namespace Cellstine

open Matrix

/-- The Gram data `(A, B, C, ξ, η, ζ)` of a cell is Niggli reduced when the
lengths increase, every doubled cross product is bounded by the shorter of the
two lengths it involves, the three cross products are all positive or all
non-positive, and the last of the Krívý–Gruber conditions holds. -/
structure IsNiggliGram (A B C xi eta zeta : ℝ) : Prop where
  pos : 0 < A
  ab : A ≤ B
  bc : B ≤ C
  xi_le : |xi| ≤ B
  eta_le : |eta| ≤ A
  zeta_le : |zeta| ≤ A
  sign : (0 < xi ∧ 0 < eta ∧ 0 < zeta) ∨ (xi ≤ 0 ∧ eta ≤ 0 ∧ zeta ≤ 0)
  sum : 0 ≤ A + B + xi + eta + zeta

/-- The squared length of the lattice vector `x a + y b + z c`. -/
def niggliValue (A B C xi eta zeta : ℝ) (x y z : ℤ) : ℝ :=
  A * (x : ℝ) ^ 2 + B * (y : ℝ) ^ 2 + C * (z : ℝ) ^ 2
    + xi * (y : ℝ) * (z : ℝ) + eta * (x : ℝ) * (z : ℝ) + zeta * (x : ℝ) * (y : ℝ)

/-- A nonzero integer has square at least one. -/
theorem one_le_sq_of_ne_zero' {p : ℤ} (hp : p ≠ 0) : 1 ≤ p ^ 2 := by
  rcases lt_or_gt_of_ne hp with h | h <;> nlinarith

/-- `p² + q² + r² - pq - pr - qr` is a positive integer unless `p = q = r`. -/
theorem one_le_sym_sub_all {p q r : ℤ} (h : ¬(p = q ∧ q = r)) :
    1 ≤ p ^ 2 + q ^ 2 + r ^ 2 - p * q - p * r - q * r := by
  have hpos : 0 < p ^ 2 + q ^ 2 + r ^ 2 - p * q - p * r - q * r := by
    rcases (by tauto : p ≠ q ∨ q ≠ r) with hne | hne
    · have h1 : 1 ≤ (p - q) ^ 2 := one_le_sq_of_ne_zero' (sub_ne_zero.mpr hne)
      nlinarith [sq_nonneg (p - r), sq_nonneg (q - r)]
    · have h1 : 1 ≤ (q - r) ^ 2 := one_le_sq_of_ne_zero' (sub_ne_zero.mpr hne)
      nlinarith [sq_nonneg (p - r), sq_nonneg (p - q)]
  omega

/-- `p² + q² + r²` is a positive integer unless `p = q = r = 0`. -/
theorem one_le_sum_sq {p q r : ℤ} (h : ¬(p = 0 ∧ q = 0 ∧ r = 0)) :
    1 ≤ p ^ 2 + q ^ 2 + r ^ 2 := by
  have hpos : 0 < p ^ 2 + q ^ 2 + r ^ 2 := by
    rcases (by tauto : p ≠ 0 ∨ q ≠ 0 ∨ r ≠ 0) with hne | hne | hne
    · nlinarith [one_le_sq_of_ne_zero' hne, sq_nonneg q, sq_nonneg r]
    · nlinarith [one_le_sq_of_ne_zero' hne, sq_nonneg p, sq_nonneg r]
    · nlinarith [one_le_sq_of_ne_zero' hne, sq_nonneg p, sq_nonneg q]
  omega

/-- `p² + q² + r² - pr - qr` is a positive integer unless `p = q = r = 0`. -/
theorem one_le_sym_sub_pr_qr {p q r : ℤ} (h : ¬(p = 0 ∧ q = 0 ∧ r = 0)) :
    1 ≤ p ^ 2 + q ^ 2 + r ^ 2 - p * r - q * r := by
  have hpos : 0 < p ^ 2 + q ^ 2 + r ^ 2 - p * r - q * r := by
    rcases (by tauto : p ≠ 0 ∨ q ≠ 0 ∨ r ≠ 0) with hne | hne | hne
    · have h1 : 1 ≤ p ^ 2 := one_le_sq_of_ne_zero' hne
      nlinarith [sq_nonneg (p - r), sq_nonneg (q - r), sq_nonneg q]
    · have h1 : 1 ≤ q ^ 2 := one_le_sq_of_ne_zero' hne
      nlinarith [sq_nonneg (p - r), sq_nonneg (q - r), sq_nonneg p]
    · have h1 : 1 ≤ r ^ 2 := one_le_sq_of_ne_zero' hne
      nlinarith [sq_nonneg (p - r), sq_nonneg (q - r), sq_nonneg p, sq_nonneg q]
  omega

/-- `p² + q² + r² - pq - qr` is a positive integer unless `p = q = r = 0`. -/
theorem one_le_sym_sub_pq_qr {p q r : ℤ} (h : ¬(p = 0 ∧ q = 0 ∧ r = 0)) :
    1 ≤ p ^ 2 + q ^ 2 + r ^ 2 - p * q - q * r := by
  have hpos : 0 < p ^ 2 + q ^ 2 + r ^ 2 - p * q - q * r := by
    rcases (by tauto : p ≠ 0 ∨ q ≠ 0 ∨ r ≠ 0) with hne | hne | hne
    · have h1 : 1 ≤ p ^ 2 := one_le_sq_of_ne_zero' hne
      nlinarith [sq_nonneg (p - q), sq_nonneg (q - r), sq_nonneg r]
    · have h1 : 1 ≤ q ^ 2 := one_le_sq_of_ne_zero' hne
      nlinarith [sq_nonneg (p - q), sq_nonneg (q - r), sq_nonneg p, sq_nonneg r]
    · have h1 : 1 ≤ r ^ 2 := one_le_sq_of_ne_zero' hne
      nlinarith [sq_nonneg (p - q), sq_nonneg (q - r), sq_nonneg p]
  omega

/-- `p² + q² + r² - pq - pr` is a positive integer unless `p = q = r = 0`. -/
theorem one_le_sym_sub_pq_pr {p q r : ℤ} (h : ¬(p = 0 ∧ q = 0 ∧ r = 0)) :
    1 ≤ p ^ 2 + q ^ 2 + r ^ 2 - p * q - p * r := by
  have hpos : 0 < p ^ 2 + q ^ 2 + r ^ 2 - p * q - p * r := by
    rcases (by tauto : p ≠ 0 ∨ q ≠ 0 ∨ r ≠ 0) with hne | hne | hne
    · have h1 : 1 ≤ p ^ 2 := one_le_sq_of_ne_zero' hne
      nlinarith [sq_nonneg (p - q), sq_nonneg (p - r), sq_nonneg q, sq_nonneg r]
    · have h1 : 1 ≤ q ^ 2 := one_le_sq_of_ne_zero' hne
      nlinarith [sq_nonneg (p - q), sq_nonneg (p - r), sq_nonneg r]
    · have h1 : 1 ≤ r ^ 2 := one_le_sq_of_ne_zero' hne
      nlinarith [sq_nonneg (p - q), sq_nonneg (p - r), sq_nonneg q]
  omega

section Bounds

variable {A B C : ℝ}

/-- The auxiliary term `q² - qr + r²` of the decomposition is never negative. -/
theorem sub_quad_nonneg (q r : ℝ) : 0 ≤ q ^ 2 - q * r + r ^ 2 := by
  nlinarith [sq_nonneg (2 * q - r), sq_nonneg r]

/-- The worst case of a Niggli form, with all three cross products working
against the sum: it still costs `A`, unless the coefficients are all equal. -/
theorem le_form_sub_all (hA : 0 < A) (hAB : A ≤ B) (hBC : B ≤ C) {p q r : ℤ}
    (h : ¬(p = q ∧ q = r)) :
    A ≤ A * (p : ℝ) ^ 2 + B * (q : ℝ) ^ 2 + C * (r : ℝ) ^ 2
      - B * ((q : ℝ) * r) - A * ((p : ℝ) * r) - A * ((p : ℝ) * q) := by
  have hS : (1 : ℝ) ≤ (p : ℝ) ^ 2 + (q : ℝ) ^ 2 + (r : ℝ) ^ 2 - p * q - p * r - q * r := by
    exact_mod_cast one_le_sym_sub_all h
  nlinarith [mul_nonneg (sub_nonneg.mpr hAB) (sub_quad_nonneg (q : ℝ) (r : ℝ)),
    mul_nonneg (sub_nonneg.mpr hBC) (sq_nonneg ((r : ℝ))),
    mul_le_mul_of_nonneg_left hS hA.le]

/-- A Niggli form losing the `b·c` and `a·c` cross products. -/
theorem le_form_sub_qr_pr (hA : 0 < A) (hAB : A ≤ B) (hBC : B ≤ C) {p q r : ℤ}
    (h : ¬(p = 0 ∧ q = 0 ∧ r = 0)) :
    A ≤ A * (p : ℝ) ^ 2 + B * (q : ℝ) ^ 2 + C * (r : ℝ) ^ 2
      - B * ((q : ℝ) * r) - A * ((p : ℝ) * r) := by
  have hS : (1 : ℝ) ≤ (p : ℝ) ^ 2 + (q : ℝ) ^ 2 + (r : ℝ) ^ 2 - p * r - q * r := by
    exact_mod_cast one_le_sym_sub_pr_qr h
  nlinarith [mul_nonneg (sub_nonneg.mpr hAB) (sub_quad_nonneg (q : ℝ) (r : ℝ)),
    mul_nonneg (sub_nonneg.mpr hBC) (sq_nonneg ((r : ℝ))),
    mul_le_mul_of_nonneg_left hS hA.le]

/-- A Niggli form losing the `b·c` and `a·b` cross products. -/
theorem le_form_sub_qr_pq (hA : 0 < A) (hAB : A ≤ B) (hBC : B ≤ C) {p q r : ℤ}
    (h : ¬(p = 0 ∧ q = 0 ∧ r = 0)) :
    A ≤ A * (p : ℝ) ^ 2 + B * (q : ℝ) ^ 2 + C * (r : ℝ) ^ 2
      - B * ((q : ℝ) * r) - A * ((p : ℝ) * q) := by
  have hS : (1 : ℝ) ≤ (p : ℝ) ^ 2 + (q : ℝ) ^ 2 + (r : ℝ) ^ 2 - p * q - q * r := by
    exact_mod_cast one_le_sym_sub_pq_qr h
  nlinarith [mul_nonneg (sub_nonneg.mpr hAB) (sub_quad_nonneg (q : ℝ) (r : ℝ)),
    mul_nonneg (sub_nonneg.mpr hBC) (sq_nonneg ((r : ℝ))),
    mul_le_mul_of_nonneg_left hS hA.le]

/-- A Niggli form losing the `a·c` and `a·b` cross products. -/
theorem le_form_sub_pr_pq (hA : 0 < A) (hAB : A ≤ B) (hBC : B ≤ C) {p q r : ℤ}
    (h : ¬(p = 0 ∧ q = 0 ∧ r = 0)) :
    A ≤ A * (p : ℝ) ^ 2 + B * (q : ℝ) ^ 2 + C * (r : ℝ) ^ 2
      - A * ((p : ℝ) * r) - A * ((p : ℝ) * q) := by
  have hS : (1 : ℝ) ≤ (p : ℝ) ^ 2 + (q : ℝ) ^ 2 + (r : ℝ) ^ 2 - p * q - p * r := by
    exact_mod_cast one_le_sym_sub_pq_pr h
  nlinarith [mul_nonneg (sub_nonneg.mpr hAB) (sq_nonneg ((q : ℝ))),
    mul_nonneg (sub_nonneg.mpr hAB) (sq_nonneg ((r : ℝ))),
    mul_nonneg (sub_nonneg.mpr hBC) (sq_nonneg ((r : ℝ))),
    mul_le_mul_of_nonneg_left hS hA.le]

/-- With no cross product working against the sum the bound is immediate. -/
theorem le_form_no_loss (hA : 0 < A) (hAB : A ≤ B) (hBC : B ≤ C) {p q r : ℤ}
    (h : ¬(p = 0 ∧ q = 0 ∧ r = 0)) :
    A ≤ A * (p : ℝ) ^ 2 + B * (q : ℝ) ^ 2 + C * (r : ℝ) ^ 2 := by
  have hS : (1 : ℝ) ≤ (p : ℝ) ^ 2 + (q : ℝ) ^ 2 + (r : ℝ) ^ 2 := by
    exact_mod_cast one_le_sum_sq h
  nlinarith [mul_nonneg (sub_nonneg.mpr hAB) (sq_nonneg ((q : ℝ))),
    mul_nonneg (sub_nonneg.mpr (hAB.trans hBC)) (sq_nonneg ((r : ℝ))),
    mul_le_mul_of_nonneg_left hS hA.le]

end Bounds

/-- The form is unchanged by inverting the lattice point through the origin. -/
theorem niggliValue_neg (A B C xi eta zeta : ℝ) (x y z : ℤ) :
    niggliValue A B C xi eta zeta (-x) (-y) (-z) = niggliValue A B C xi eta zeta x y z := by
  simp only [niggliValue, Int.cast_neg]
  ring

/-- The type I case (all three cross products positive) for a lattice point with
`0 ≤ x`.  The three products `yz`, `xz`, `xy` have a product that is a square,
so at most two of them can be negative, and each pattern is one of the four
quadratics bounded in `Bounds`. -/
theorem niggli_first_minimum_typeI {A B C xi eta zeta : ℝ} (hA : 0 < A) (hAB : A ≤ B)
    (hBC : B ≤ C) (hxi : 0 < xi) (hxi' : xi ≤ B) (heta : 0 < eta) (heta' : eta ≤ A)
    (hzeta : 0 < zeta) (hzeta' : zeta ≤ A) {x y z : ℤ} (hx : 0 ≤ x)
    (hxyz : ¬(x = 0 ∧ y = 0 ∧ z = 0)) :
    A ≤ niggliValue A B C xi eta zeta x y z := by
  have hxr : (0 : ℝ) ≤ (x : ℝ) := by exact_mod_cast hx
  rcases le_or_gt 0 y with hy | hy <;> rcases le_or_gt 0 z with hz | hz
  · -- every product is non-negative
    have hyr : (0 : ℝ) ≤ (y : ℝ) := by exact_mod_cast hy
    have hzr : (0 : ℝ) ≤ (z : ℝ) := by exact_mod_cast hz
    have key := le_form_no_loss hA hAB hBC hxyz
    simp only [niggliValue]
    nlinarith [mul_nonneg (mul_nonneg hxi.le hyr) hzr, mul_nonneg (mul_nonneg heta.le hxr) hzr,
      mul_nonneg (mul_nonneg hzeta.le hxr) hyr]
  · -- `yz` and `xz` are non-positive
    have hyr : (0 : ℝ) ≤ (y : ℝ) := by exact_mod_cast hy
    have hzr : (0 : ℝ) ≤ ((-z : ℤ) : ℝ) := by exact_mod_cast neg_nonneg.mpr hz.le
    have hzero : ¬(x = 0 ∧ y = 0 ∧ -z = 0) := by rintro ⟨rfl, rfl, hz0⟩; omega
    have key := le_form_sub_qr_pr (p := x) (q := y) (r := -z) hA hAB hBC hzero
    have hqr : (0 : ℝ) ≤ (y : ℝ) * ((-z : ℤ) : ℝ) := mul_nonneg hyr hzr
    have hpr : (0 : ℝ) ≤ (x : ℝ) * ((-z : ℤ) : ℝ) := mul_nonneg hxr hzr
    simp only [niggliValue]
    push_cast at key ⊢
    nlinarith [mul_le_mul_of_nonneg_right hxi' (by push_cast at hqr; linarith : (0:ℝ) ≤ (y : ℝ) * (-(z : ℝ))),
      mul_le_mul_of_nonneg_right heta' (by push_cast at hpr; linarith : (0:ℝ) ≤ (x : ℝ) * (-(z : ℝ))),
      mul_nonneg (mul_nonneg hzeta.le hxr) hyr]
  · -- `yz` and `xy` are non-positive
    have hyr : (0 : ℝ) ≤ ((-y : ℤ) : ℝ) := by exact_mod_cast neg_nonneg.mpr hy.le
    have hzr : (0 : ℝ) ≤ (z : ℝ) := by exact_mod_cast hz
    have hzero : ¬(x = 0 ∧ -y = 0 ∧ z = 0) := by rintro ⟨rfl, hy0, rfl⟩; omega
    have key := le_form_sub_qr_pq (p := x) (q := -y) (r := z) hA hAB hBC hzero
    simp only [niggliValue]
    push_cast at key hyr ⊢
    nlinarith [mul_le_mul_of_nonneg_right hxi' (mul_nonneg hyr hzr),
      mul_le_mul_of_nonneg_right hzeta' (mul_nonneg hxr hyr),
      mul_nonneg (mul_nonneg heta.le hxr) hzr]
  · -- `xz` and `xy` are non-positive
    have hyr : (0 : ℝ) ≤ ((-y : ℤ) : ℝ) := by exact_mod_cast neg_nonneg.mpr hy.le
    have hzr : (0 : ℝ) ≤ ((-z : ℤ) : ℝ) := by exact_mod_cast neg_nonneg.mpr hz.le
    have hzero : ¬(x = 0 ∧ -y = 0 ∧ -z = 0) := by rintro ⟨rfl, hy0, hz0⟩; omega
    have key := le_form_sub_pr_pq (p := x) (q := -y) (r := -z) hA hAB hBC hzero
    simp only [niggliValue]
    push_cast at key hyr hzr ⊢
    nlinarith [mul_le_mul_of_nonneg_right heta' (mul_nonneg hxr hzr),
      mul_le_mul_of_nonneg_right hzeta' (mul_nonneg hxr hyr),
      mul_nonneg (mul_nonneg hxi.le hyr) hzr]

/-- The type II bound on non-negative coefficients.  Either the three
coefficients differ, and `le_form_sub_all` applies, or they agree and the last
Krívý–Gruber condition gives the bound directly. -/
theorem le_form_typeII {A B C xi eta zeta : ℝ} (hA : 0 < A) (hAB : A ≤ B) (hBC : B ≤ C)
    (hxi' : -B ≤ xi) (heta' : -A ≤ eta) (hzeta' : -A ≤ zeta)
    (hsum : 0 ≤ A + B + xi + eta + zeta) {p q r : ℤ} (hp : 0 ≤ p) (hq : 0 ≤ q) (hr : 0 ≤ r)
    (h0 : ¬(p = 0 ∧ q = 0 ∧ r = 0)) :
    A ≤ A * (p : ℝ) ^ 2 + B * (q : ℝ) ^ 2 + C * (r : ℝ) ^ 2
      + xi * ((q : ℝ) * r) + eta * ((p : ℝ) * r) + zeta * ((p : ℝ) * q) := by
  have hpr : (0 : ℝ) ≤ (p : ℝ) := by exact_mod_cast hp
  have hqr : (0 : ℝ) ≤ (q : ℝ) := by exact_mod_cast hq
  have hrr : (0 : ℝ) ≤ (r : ℝ) := by exact_mod_cast hr
  by_cases hequal : p = q ∧ q = r
  · obtain ⟨hpq, hqr'⟩ := hequal
    subst hpq
    subst hqr'
    have hp1 : 1 ≤ p := by
      rcases (by tauto : p ≠ 0 ∨ p ≠ 0 ∨ p ≠ 0) with hne | hne | hne <;> omega
    have hpsq : (1 : ℝ) ≤ (p : ℝ) ^ 2 := by
      have : (1 : ℝ) ≤ (p : ℝ) := by exact_mod_cast hp1
      nlinarith
    nlinarith [mul_le_mul_of_nonneg_left hpsq (by linarith : (0:ℝ) ≤ A + B + xi + eta + zeta),
      mul_le_mul_of_nonneg_left hpsq (by linarith : (0:ℝ) ≤ C)]
  · have key := le_form_sub_all (p := p) (q := q) (r := r) hA hAB hBC hequal
    nlinarith [mul_le_mul_of_nonneg_right hxi' (mul_nonneg hqr hrr),
      mul_le_mul_of_nonneg_right heta' (mul_nonneg hpr hrr),
      mul_le_mul_of_nonneg_right hzeta' (mul_nonneg hpr hqr)]

/-- The type II case (no cross product positive).  Replacing each coordinate by
its absolute value can only lower the form, so `le_form_typeII` applies. -/
theorem niggli_first_minimum_typeII {A B C xi eta zeta : ℝ} (hA : 0 < A) (hAB : A ≤ B)
    (hBC : B ≤ C) (hxi : xi ≤ 0) (hxi' : -B ≤ xi) (heta : eta ≤ 0) (heta' : -A ≤ eta)
    (hzeta : zeta ≤ 0) (hzeta' : -A ≤ zeta) (hsum : 0 ≤ A + B + xi + eta + zeta)
    {x y z : ℤ} (hxyz : ¬(x = 0 ∧ y = 0 ∧ z = 0)) :
    A ≤ niggliValue A B C xi eta zeta x y z := by
  have h0 : ¬(|x| = 0 ∧ |y| = 0 ∧ |z| = 0) := by
    rintro ⟨hx0, hy0, hz0⟩
    exact hxyz ⟨abs_eq_zero.mp hx0, abs_eq_zero.mp hy0, abs_eq_zero.mp hz0⟩
  have key := le_form_typeII hA hAB hBC hxi' heta' hzeta' hsum (p := |x|) (q := |y|) (r := |z|)
    (abs_nonneg x) (abs_nonneg y) (abs_nonneg z) h0
  have hyz : (y : ℝ) * z ≤ ((|y| : ℤ) : ℝ) * ((|z| : ℤ) : ℝ) := by
    push_cast
    exact le_trans (le_abs_self _) (by rw [abs_mul])
  have hxz : (x : ℝ) * z ≤ ((|x| : ℤ) : ℝ) * ((|z| : ℤ) : ℝ) := by
    push_cast
    exact le_trans (le_abs_self _) (by rw [abs_mul])
  have hxy : (x : ℝ) * y ≤ ((|x| : ℤ) : ℝ) * ((|y| : ℤ) : ℝ) := by
    push_cast
    exact le_trans (le_abs_self _) (by rw [abs_mul])
  have h1 : xi * (((|y| : ℤ) : ℝ) * ((|z| : ℤ) : ℝ)) ≤ xi * ((y : ℝ) * z) :=
    mul_le_mul_of_nonpos_left hyz hxi
  have h2 : eta * (((|x| : ℤ) : ℝ) * ((|z| : ℤ) : ℝ)) ≤ eta * ((x : ℝ) * z) :=
    mul_le_mul_of_nonpos_left hxz heta
  have h3 : zeta * (((|x| : ℤ) : ℝ) * ((|y| : ℤ) : ℝ)) ≤ zeta * ((x : ℝ) * y) :=
    mul_le_mul_of_nonpos_left hxy hzeta
  have hsqx : ((|x| : ℤ) : ℝ) ^ 2 = (x : ℝ) ^ 2 := by push_cast; exact sq_abs _
  have hsqy : ((|y| : ℤ) : ℝ) ^ 2 = (y : ℝ) ^ 2 := by push_cast; exact sq_abs _
  have hsqz : ((|z| : ℤ) : ℝ) ^ 2 = (z : ℝ) ^ 2 := by push_cast; exact sq_abs _
  rw [hsqx, hsqy, hsqz] at key
  simp only [niggliValue]
  nlinarith [key, h1, h2, h3]

/-- **First successive minimum in three dimensions.**  In a Niggli-reduced cell
no nonzero lattice vector is shorter than the first basis vector. -/
theorem niggli_first_minimum {A B C xi eta zeta : ℝ} (h : IsNiggliGram A B C xi eta zeta)
    {x y z : ℤ} (hxyz : ¬(x = 0 ∧ y = 0 ∧ z = 0)) :
    A ≤ niggliValue A B C xi eta zeta x y z := by
  have hxi := abs_le.mp h.xi_le
  have heta := abs_le.mp h.eta_le
  have hzeta := abs_le.mp h.zeta_le
  rcases h.sign with ⟨hxi0, heta0, hzeta0⟩ | ⟨hxi0, heta0, hzeta0⟩
  · rcases le_or_gt 0 x with hx | hx
    · exact niggli_first_minimum_typeI h.pos h.ab h.bc hxi0 hxi.2 heta0 heta.2 hzeta0 hzeta.2 hx hxyz
    · have hneg : ¬((-x) = 0 ∧ (-y) = 0 ∧ (-z) = 0) := by
        rintro ⟨hx0, hy0, hz0⟩
        exact hxyz ⟨by omega, by omega, by omega⟩
      have := niggli_first_minimum_typeI h.pos h.ab h.bc hxi0 hxi.2 heta0 heta.2 hzeta0 hzeta.2
        (x := -x) (y := -y) (z := -z) (by omega) hneg
      rwa [niggliValue_neg] at this
  · exact niggli_first_minimum_typeII h.pos h.ab h.bc hxi0 hxi.1 heta0 heta.1 hzeta0 hzeta.1
      h.sum hxyz

/-- The space-vector form of `Cellstine.niggli_first_minimum`: in a Niggli-reduced
cell the first basis vector is a shortest nonzero lattice vector. -/
theorem niggli_norm_sq_ge {a b c : Fin 3 → ℝ}
    (h : IsNiggliGram (a ⬝ᵥ a) (b ⬝ᵥ b) (c ⬝ᵥ c) (2 * (b ⬝ᵥ c)) (2 * (a ⬝ᵥ c)) (2 * (a ⬝ᵥ b)))
    {x y z : ℤ} (hxyz : ¬(x = 0 ∧ y = 0 ∧ z = 0)) :
    a ⬝ᵥ a ≤ ((x : ℝ) • a + (y : ℝ) • b + (z : ℝ) • c) ⬝ᵥ
      ((x : ℝ) • a + (y : ℝ) • b + (z : ℝ) • c) := by
  have hexpand : ((x : ℝ) • a + (y : ℝ) • b + (z : ℝ) • c) ⬝ᵥ
      ((x : ℝ) • a + (y : ℝ) • b + (z : ℝ) • c)
      = niggliValue (a ⬝ᵥ a) (b ⬝ᵥ b) (c ⬝ᵥ c) (2 * (b ⬝ᵥ c)) (2 * (a ⬝ᵥ c)) (2 * (a ⬝ᵥ b))
        x y z := by
    simp only [niggliValue, add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul,
      smul_eq_mul, dotProduct_comm b a, dotProduct_comm c a, dotProduct_comm c b]
    ring
  rw [hexpand]
  exact niggli_first_minimum h hxyz

end Cellstine
