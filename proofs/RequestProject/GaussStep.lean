import Mathlib
import RequestProject.LagrangeGauss

/-!
# One round of Lagrange–Gauss reduction, and its boundary

`core/reduction.py::plane_reduce` and the two other copies of the reduction in
the tree (`moire/search/gram_lattice.py`, `interface/surface/stacking.py`) all
run the same round: with `A = b₁ · b₁`, `B = b₁ · b₂` and `C = b₂ · b₂`, replace
`b₂` by `b₂ - m b₁` for the nearest integer `m` to `B / A`, and stop when that
integer is zero.  Stopping is the reduction condition `2 |B| ≤ A`.

The exact rule does not terminate in floating point.  On the boundary
`2 |B| = A` -- which every 120 degree cell reaches, so every hexagonal surface
does -- the nearest integer is `±1/2` rounded away from the boundary, and
`gaussStep_boundary_involutive` below shows what that step does: it leaves `C`
exactly where it was and only flips the sign of `B`, so the next round undoes it
and the rounds oscillate for ever.  The three modules therefore call
`cellstine.core.reduction.gauss_reduction_multiplier`, which reports a `B`
within a rounding width `t` of the boundary as already reduced.

What that costs is bounded here.  `gaussStep_boundary_involutive` is the
oscillation itself; `gaussStep_lt_of_not_reduced` says that away from the
boundary a round is genuine progress, so the loop only ever stops early *at* the
boundary; and `first_minimum_slack` says that a basis accepted with the slack
`t` still bounds every nonzero lattice vector by `A - t`, so the reported
shortest length is wrong by at most the rounding width.

## Main results

* `Cellstine.gramValue_gaussStep`
* `Cellstine.gaussStep_boundary_involutive`
* `Cellstine.gaussStep_lt_of_not_reduced`
* `Cellstine.isReducedGram_of_boundary`
* `Cellstine.first_minimum_slack`
-/

namespace Cellstine

/-- The Gram triple after replacing `b₂` by `b₂ - m b₁`. -/
def gaussStep (A B C : ℝ) (m : ℤ) : ℝ × ℝ × ℝ :=
  (A, B - (m : ℝ) * A, C - 2 * (m : ℝ) * B + (m : ℝ) ^ 2 * A)

@[simp] theorem gaussStep_fst (A B C : ℝ) (m : ℤ) : (gaussStep A B C m).1 = A := rfl

/-- A round of the reduction is a change of basis: the lattice does not move, so
every lattice vector keeps its length, at relabelled coefficients. -/
theorem gramValue_gaussStep (A B C : ℝ) (k m n : ℤ) :
    gramValue A (gaussStep A B C k).2.1 (gaussStep A B C k).2.2 (m + k * n) n
      = gramValue A B C m n := by
  simp only [gramValue, gaussStep, Int.cast_add, Int.cast_mul]
  ring

/-- **The oscillation.**  On the boundary `2 B = A` the step with `m = 1` leaves
the second length exactly as it was and only flips the sign of the cross term,
so the round that follows undoes it: the exact rule cycles for ever. -/
theorem gaussStep_boundary_involutive {A B C : ℝ} (h : 2 * B = A) :
    gaussStep A B C 1 = (A, -B, C) ∧ gaussStep A (-B) C (-1) = (A, B, C) := by
  constructor
  · show (A, B - ((1 : ℤ) : ℝ) * A, C - 2 * ((1 : ℤ) : ℝ) * B + ((1 : ℤ) : ℝ) ^ 2 * A)
        = (A, -B, C)
    push_cast
    rw [Prod.mk.injEq, Prod.mk.injEq]
    exact ⟨rfl, by linarith, by linarith⟩
  · show (A, -B - ((-1 : ℤ) : ℝ) * A, C - 2 * ((-1 : ℤ) : ℝ) * (-B) + ((-1 : ℤ) : ℝ) ^ 2 * A)
        = (A, B, C)
    push_cast
    rw [Prod.mk.injEq, Prod.mk.injEq]
    exact ⟨rfl, by linarith, by linarith⟩

/-- On the boundary the basis is already reduced, so stopping there loses
nothing: `Cellstine.first_minimum` and `Cellstine.second_minimum` apply. -/
theorem isReducedGram_of_boundary {A B C : ℝ} (hA : 0 < A) (hAC : A ≤ C)
    (h : 2 * |B| = A) : IsReducedGram A B C :=
  ⟨hA, hAC, le_of_eq h⟩

/-- **Away from the boundary a round is progress.**  If `2 |B| > A` then the
nearest integer to `B / A` strictly shortens the second basis vector, so the
loop cannot stop early anywhere but at the boundary. -/
theorem gaussStep_lt_of_not_reduced {A B C : ℝ} (hA : 0 < A) (h : A < 2 * |B|) :
    (gaussStep A B C (round (B / A))).2.2 < C := by
  set m : ℤ := round (B / A) with hm
  have hA' : A ≠ 0 := ne_of_gt hA
  -- the shear leaves the second vector within `A / 2` of the first vector's line
  have hround : |B / A - (m : ℝ)| ≤ 1 / 2 := abs_sub_round (B / A)
  have hsplit : B - (m : ℝ) * A = A * (B / A - (m : ℝ)) := by field_simp
  have hD : |B - (m : ℝ) * A| ≤ A / 2 := by
    rw [hsplit, abs_mul, abs_of_pos hA]
    nlinarith [abs_nonneg (B / A - (m : ℝ))]
  have hB : A / 2 < |B| := by linarith
  have hsq : (B - (m : ℝ) * A) ^ 2 < B ^ 2 := by
    have h1 : |B - (m : ℝ) * A| < |B| := lt_of_le_of_lt hD hB
    have h2 : (0 : ℝ) ≤ |B - (m : ℝ) * A| := abs_nonneg _
    nlinarith [sq_abs (B - (m : ℝ) * A), sq_abs B]
  have hkey : ((m : ℝ) ^ 2 * A - 2 * (m : ℝ) * B) * A = (B - (m : ℝ) * A) ^ 2 - B ^ 2 := by
    ring
  have hneg : (m : ℝ) ^ 2 * A - 2 * (m : ℝ) * B < 0 := by
    nlinarith [hkey, hsq, hA]
  show C - 2 * (m : ℝ) * B + (m : ℝ) ^ 2 * A < C
  linarith

/-- **The cost of the slack.**  A basis accepted with `2 |B| ≤ A + t` -- the
rounding width the implementations allow -- still bounds every nonzero lattice
vector: none is shorter than `A - t`.  With `t = 256 ε max(|B|, A)` that is the
reported length to within a few hundred units in the last place, and with
`t = 0` it is `Cellstine.first_minimum`. -/
theorem first_minimum_slack {A B C t : ℝ} (ht : 0 ≤ t) (htA : t ≤ A)
    (hAC : A ≤ C) (hB : 2 * |B| ≤ A + t) {m n : ℤ} (hmn : ¬(m = 0 ∧ n = 0)) :
    A - t ≤ gramValue A B C m n := by
  set u : ℝ := |(m : ℝ)| with hu
  set v : ℝ := |(n : ℝ)| with hv
  have hu0 : 0 ≤ u := abs_nonneg _
  have hv0 : 0 ≤ v := abs_nonneg _
  have husq : u ^ 2 = (m : ℝ) ^ 2 := sq_abs _
  have hvsq : v ^ 2 = (n : ℝ) ^ 2 := sq_abs _
  -- the cross term is bounded below by `-u v (A + t)`
  have habs : |2 * (m : ℝ) * (n : ℝ) * B| = 2 * u * v * |B| := by
    rw [hu, hv, abs_mul, abs_mul, abs_mul]
    norm_num
  have hcross : -(u * v * (A + t)) ≤ 2 * (m : ℝ) * (n : ℝ) * B := by
    have h1 : |2 * (m : ℝ) * (n : ℝ) * B| ≤ u * v * (A + t) := by
      rw [habs]
      nlinarith [mul_le_mul_of_nonneg_left hB (mul_nonneg hu0 hv0)]
    linarith [(abs_le.mp h1).1]
  -- `u² - u v + v² ≥ 1` and `u v ≤ u² - u v + v²`, using that `u` and `v` are integers
  have hone : (1 : ℝ) ≤ u ^ 2 - u * v + v ^ 2 := by
    by_cases hm0 : m = 0
    · have hn0 : n ≠ 0 := by tauto
      have hv1 : 1 ≤ v := abs_ge_one_of_ne_zero hn0
      have huz : u = 0 := by simp [hu, hm0]
      rw [huz]
      nlinarith
    · have hu1 : 1 ≤ u := abs_ge_one_of_ne_zero hm0
      by_cases hn0 : n = 0
      · have hvz : v = 0 := by simp [hv, hn0]
        rw [hvz]
        nlinarith
      · have hv1 : 1 ≤ v := abs_ge_one_of_ne_zero hn0
        nlinarith [sq_nonneg (u - v)]
  have hle : u * v ≤ u ^ 2 - u * v + v ^ 2 := by nlinarith [sq_nonneg (u - v)]
  have hexpand : A * u ^ 2 - u * v * (A + t) + C * v ^ 2 ≤ gramValue A B C m n := by
    simp only [gramValue]
    nlinarith [hcross, husq, hvsq]
  have hC : A * v ^ 2 ≤ C * v ^ 2 := by nlinarith [sq_nonneg v]
  have hbound : A * (u ^ 2 - u * v + v ^ 2) - t * (u * v) ≤ gramValue A B C m n := by
    nlinarith [hexpand, hC]
  have hslack : t * (u * v) ≤ t * (u ^ 2 - u * v + v ^ 2) :=
    mul_le_mul_of_nonneg_left hle ht
  have hgrow : (A - t) * 1 ≤ (A - t) * (u ^ 2 - u * v + v ^ 2) :=
    mul_le_mul_of_nonneg_left hone (by linarith)
  nlinarith [hbound, hslack, hgrow]

end Cellstine
