import Mathlib

/-!
# The strain resolution of the interface match ranking

`interface/workflow/lattice_match.py` ranks the commensurate matches it finds by
strain first, then by cell size, then by area, then by twist.  Ranking on the raw
strain would be wrong: a strain is the logarithm of a ratio of two floating-point
cell metrics, so two matches that are *the same* deformation reached through
different but equivalent integer supercells differ in the last couple of bits,
and the raw comparison would let that noise decide which of two physically
equally strained matches is offered first -- in general putting the larger cell
in front.

`match_order_key` therefore compares the strain only after snapping it to a grid
of spacing `STRAIN_ORDER_RESOLUTION`, i.e. it sorts on `q * round (strain / q)`.
This file proves that this snapping does exactly what the module claims, and
nothing worse:

* **It never reorders a genuine difference** (`Cellstine.lt_of_quantise_lt`,
  `Cellstine.strain_lt_or_tie`).  If the snapped strains disagree, the raw
  strains disagree the same way, so a more strained match is never offered ahead
  of a less strained one; and if they agree, the two raw strains are within `q`
  of each other, so the size/area/twist tie-break is being applied to a genuine
  tie.

* **It never merges more than the stated resolution**
  (`Cellstine.quantise_lt_of_add_lt`).  Two strains that differ by more than `q`
  always land in different buckets, so the tie-break can never override a strain
  difference the user could care about.

The statements are proved for any rounding rule that is monotone and lands within
half a unit -- `Cellstine.RoundingRule` -- because Python's `round` breaks ties to
even while Lean's `round` breaks them upwards, and the guarantees must not depend
on which convention is in force.  `Cellstine.roundRule` records that Lean's
`round` is one such rule.
-/

namespace Cellstine

/-- A rounding rule: a map to the integers that is monotone and never moves a
number by more than half a unit.  Round-half-up and round-half-to-even, the two
conventions in play between Lean and Python, are both of this kind. -/
structure RoundingRule where
  /-- The underlying map to the integers. -/
  toFun : ℝ → ℤ
  /-- Rounding preserves order. -/
  mono : Monotone toFun
  /-- Rounding moves a number by at most half a unit. -/
  close : ∀ x : ℝ, |(toFun x : ℝ) - x| ≤ 1 / 2

/-- Lean's `round` is a rounding rule. -/
noncomputable def roundRule : RoundingRule where
  toFun := round
  mono := fun _ _ h => by
    simp only [round_eq]
    exact Int.floor_mono (by linarith)
  close := fun x => by
    have := abs_sub_round x
    rw [abs_sub_comm] at this
    linarith

/-- The snapped value `q * round (x / q)` that `match_order_key` compares on. -/
noncomputable def quantise (R : RoundingRule) (q x : ℝ) : ℝ :=
  q * (R.toFun (x / q) : ℝ)

/-- Snapping moves a strain by at most half the resolution. -/
theorem abs_quantise_sub_self_le (R : RoundingRule) {q : ℝ} (hq : 0 < q) (x : ℝ) :
    |quantise R q x - x| ≤ q / 2 := by
  have hx : quantise R q x - x = q * ((R.toFun (x / q) : ℝ) - x / q) := by
    unfold quantise
    field_simp
  rw [hx, abs_mul, abs_of_pos hq]
  calc q * |(R.toFun (x / q) : ℝ) - x / q| ≤ q * (1 / 2) := by
        exact mul_le_mul_of_nonneg_left (R.close _) hq.le
    _ = q / 2 := by ring

/-- Snapping is order preserving. -/
theorem quantise_mono (R : RoundingRule) {q : ℝ} (hq : 0 < q) :
    Monotone (quantise R q) := by
  intro x y hxy
  have hdiv : x / q ≤ y / q := (div_le_div_iff_of_pos_right hq).mpr hxy
  have := R.mono hdiv
  have : ((R.toFun (x / q) : ℝ)) ≤ (R.toFun (y / q) : ℝ) := by exact_mod_cast this
  exact mul_le_mul_of_nonneg_left this hq.le

/-- If the snapped strains disagree, so do the raw strains, and in the same
direction: the ranking never puts a more strained match ahead of a less strained
one. -/
theorem lt_of_quantise_lt (R : RoundingRule) {q x y : ℝ} (hq : 0 < q)
    (h : quantise R q x < quantise R q y) : x < y := by
  by_contra hc
  exact absurd (quantise_mono R hq (not_lt.mp hc)) (not_le.mpr h)

/-- If the snapped strains agree, the raw strains are within one resolution step,
so the size/area/twist tie-break is resolving a genuine tie. -/
theorem abs_sub_le_of_quantise_eq (R : RoundingRule) {q x y : ℝ} (hq : 0 < q)
    (h : quantise R q x = quantise R q y) : |x - y| ≤ q := by
  have hx := abs_quantise_sub_self_le R hq x
  have hy := abs_quantise_sub_self_le R hq y
  rw [abs_le] at hx hy ⊢
  constructor <;> linarith [hx.1, hx.2, hy.1, hy.2, h.ge, h.le]

/-- Two strains further apart than the resolution always land in different
buckets: the snapping merges nothing beyond what it advertises. -/
theorem quantise_lt_of_add_lt (R : RoundingRule) {q x y : ℝ} (hq : 0 < q)
    (h : x + q < y) : quantise R q x < quantise R q y := by
  have hx := abs_quantise_sub_self_le R hq x
  have hy := abs_quantise_sub_self_le R hq y
  have hx' : quantise R q x ≤ x + q / 2 := by
    have := (abs_le.mp hx).2; linarith
  have hy' : y - q / 2 ≤ quantise R q y := by
    have := (abs_le.mp hy).1; linarith
  linarith

/-- The soundness of the whole first component of `match_order_key`: whenever the
ranking offers `x` no later than `y`, either `x` really is the less strained
match, or the two are equally strained to within the declared resolution. -/
theorem strain_lt_or_tie (R : RoundingRule) {q x y : ℝ} (hq : 0 < q)
    (h : quantise R q x ≤ quantise R q y) : x < y ∨ |x - y| ≤ q := by
  rcases lt_or_eq_of_le h with hlt | heq
  · exact Or.inl (lt_of_quantise_lt R hq hlt)
  · exact Or.inr (abs_sub_le_of_quantise_eq R hq heq)

end Cellstine
