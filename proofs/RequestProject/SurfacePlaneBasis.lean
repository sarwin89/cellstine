import Mathlib
import RequestProject.LagrangeGauss

/-!
# The surface cell really is a primitive cell of the plane lattice

`interface/surface/surface_cell.py` builds the two-dimensional cell of a Miller
plane by enumerating the lattice vectors that lie in the plane and then picking a
pair.  The pair it picks is *not* the one of least area: it minimises the longer
of the two lengths first, breaks ties on the sum of the lengths, and only then on
the area.  Nothing about that rule says the winner spans the plane lattice rather
than a sublattice of it — and a sublattice would silently multiply the number of
atoms in every slab built from it.

This file shows the rule is nevertheless exact.  Working in the Gram coordinates
`A = e₁·e₁`, `B = e₁·e₂`, `C = e₂·e₂` of a Lagrange–Gauss reduced basis of the
plane lattice (`Cellstine.IsReducedGram`, from `RequestProject/LagrangeGauss.lean`):

* `Cellstine.gram_pair_det` — the Gram determinant of a pair of lattice vectors
  is the squared index of the pair times the Gram determinant of the lattice.
* `Cellstine.abs_pairDet_eq_one_of_minima` — a pair whose two lengths are the two
  successive minima is a basis.  The proof is the area comparison: a reduced cell
  has area at least `(√3/2) λ₁ λ₂`, while any pair has area at most `λ₁ λ₂`, so
  the index is below `2/√3` and therefore `1`.
* `Cellstine.abs_pairDet_eq_one_of_minimal` — the rule the code applies (least
  longer length, then least total length) selects exactly such a pair, so the
  surface cell it returns is primitive.

The last step of the routine turns a `60°` cell into the conventional `120°` one
by replacing `b` with `b - a`:

* `Cellstine.hexagonal_of_cos_ge_half` — a reduced cell can only have an angle of
  `60°` or less when it is hexagonal, `‖a‖ = ‖b‖` and `a·b = ‖a‖²/2`;
* `Cellstine.shear_gram_of_hexagonal` — and then `(a, b - a)` has the same two
  lengths and angle `120°`, and is still a basis (`Cellstine.pairDet_shear`).

So the reported surface cell is a primitive cell whose cell angle always lies in
`(60°, 120°]` — `Cellstine.two_abs_gramInner_le_of_minima` and
`Cellstine.two_abs_gramInner_le_sqrt` give the two-sided bound `|cos γ| ≤ 1/2`,
and the shear removes the single sharp case `γ = 60°`.
-/

namespace Cellstine

/-- The inner product of two lattice vectors in Gram coordinates. -/
def gramInner (A B C : ℝ) (m₁ n₁ m₂ n₂ : ℤ) : ℝ :=
  (m₁ : ℝ) * (m₂ : ℝ) * A + ((m₁ : ℝ) * (n₂ : ℝ) + (n₁ : ℝ) * (m₂ : ℝ)) * B
    + (n₁ : ℝ) * (n₂ : ℝ) * C

/-- The index of the pair of lattice vectors `(m₁, n₁)`, `(m₂, n₂)`: the number of
lattice points per cell they span. -/
def pairDet (m₁ n₁ m₂ n₂ : ℤ) : ℤ := m₁ * n₂ - n₁ * m₂

theorem gramInner_self (A B C : ℝ) (m n : ℤ) :
    gramInner A B C m n m n = gramValue A B C m n := by
  simp [gramInner, gramValue]; ring

/-- **The area of a pair scales with its index.**  The Gram determinant of the
pair is the squared index times the Gram determinant of the lattice. -/
theorem gram_pair_det (A B C : ℝ) (m₁ n₁ m₂ n₂ : ℤ) :
    gramValue A B C m₁ n₁ * gramValue A B C m₂ n₂ - gramInner A B C m₁ n₁ m₂ n₂ ^ 2
      = ((pairDet m₁ n₁ m₂ n₂ : ℤ) : ℝ) ^ 2 * (A * C - B ^ 2) := by
  simp only [gramValue, gramInner, pairDet, Int.cast_sub, Int.cast_mul]
  ring

/-- A reduced cell is far from degenerate: its squared area is at least three
quarters of `A * C`, i.e. its angle lies in `[60°, 120°]`. -/
theorem three_quarters_le_gramDet {A B C : ℝ} (h : IsReducedGram A B C) :
    3 / 4 * (A * C) ≤ A * C - B ^ 2 := by
  have hA := h.pos
  have hC := h.le
  have hB := h.cross
  have habs : |B| ≤ A / 2 := by linarith
  have hsq : B ^ 2 ≤ (A / 2) ^ 2 := by
    have := abs_le_abs habs (by linarith [abs_nonneg B])
    nlinarith [sq_abs B, abs_nonneg B]
  nlinarith

/-- **A pair realising the two successive minima is a basis.**  Its index cannot
exceed `2/√3`, so it is `1`. -/
theorem abs_pairDet_eq_one_of_minima {A B C : ℝ} (h : IsReducedGram A B C)
    {m₁ n₁ m₂ n₂ : ℤ} (hu : gramValue A B C m₁ n₁ = A) (hv : gramValue A B C m₂ n₂ = C)
    (hd : pairDet m₁ n₁ m₂ n₂ ≠ 0) : (pairDet m₁ n₁ m₂ n₂).natAbs = 1 := by
  set D := pairDet m₁ n₁ m₂ n₂ with hD
  have hAC : 0 < A * C := mul_pos h.pos (lt_of_lt_of_le h.pos h.le)
  have hid := gram_pair_det A B C m₁ n₁ m₂ n₂
  rw [hu, hv, ← hD] at hid
  have harea : ((D : ℤ) : ℝ) ^ 2 * (A * C - B ^ 2) ≤ A * C := by
    nlinarith [sq_nonneg (gramInner A B C m₁ n₁ m₂ n₂)]
  have hlow := three_quarters_le_gramDet h
  have hDsq : ((D : ℤ) : ℝ) ^ 2 ≤ 4 / 3 := by
    nlinarith [sq_nonneg ((D : ℤ) : ℝ)]
  have : D ^ 2 ≤ 1 := by
    by_contra hcon
    push_neg at hcon
    have h2 : (2 : ℤ) ≤ D ^ 2 := hcon
    have : (2 : ℝ) ≤ ((D : ℤ) : ℝ) ^ 2 := by exact_mod_cast h2
    linarith
  have hrange : -1 ≤ D ∧ D ≤ 1 := ⟨by nlinarith, by nlinarith⟩
  omega

theorem gramValue_sub (A B C : ℝ) (m₁ n₁ m₂ n₂ : ℤ) :
    gramValue A B C (m₂ - m₁) (n₂ - n₁) =
      gramValue A B C m₂ n₂ - 2 * gramInner A B C m₁ n₁ m₂ n₂ + gramValue A B C m₁ n₁ := by
  simp only [gramValue, gramInner, Int.cast_sub]
  ring

theorem gramValue_add (A B C : ℝ) (m₁ n₁ m₂ n₂ : ℤ) :
    gramValue A B C (m₂ + m₁) (n₂ + n₁) =
      gramValue A B C m₂ n₂ + 2 * gramInner A B C m₁ n₁ m₂ n₂ + gramValue A B C m₁ n₁ := by
  simp only [gramValue, gramInner, Int.cast_add]
  ring

/-- Replacing `b` by `b - a` keeps the pair a basis. -/
theorem pairDet_shear (m₁ n₁ m₂ n₂ : ℤ) :
    pairDet m₁ n₁ (m₂ - m₁) (n₂ - n₁) = pairDet m₁ n₁ m₂ n₂ := by
  simp only [pairDet]; ring

theorem pairDet_shear_add (m₁ n₁ m₂ n₂ : ℤ) :
    pairDet m₁ n₁ (m₂ + m₁) (n₂ + n₁) = pairDet m₁ n₁ m₂ n₂ := by
  simp only [pairDet]; ring

/-- Two independent lattice vectors cannot both be shorter than the second
minimum. -/
theorem le_max_gramValue_of_pairDet_ne_zero {A B C : ℝ} (h : IsReducedGram A B C)
    {m₁ n₁ m₂ n₂ : ℤ} (hd : pairDet m₁ n₁ m₂ n₂ ≠ 0) :
    C ≤ max (gramValue A B C m₁ n₁) (gramValue A B C m₂ n₂) := by
  by_cases hn₁ : n₁ = 0
  · by_cases hn₂ : n₂ = 0
    · exact absurd (by simp [pairDet, hn₁, hn₂]) hd
    · exact le_trans (second_minimum h hn₂) (le_max_right _ _)
  · exact le_trans (second_minimum h hn₁) (le_max_left _ _)

/-- **A pair realising the two minima is itself reduced**: neither `b - a` nor
`b + a` can be shorter than `b`, so `2|a·b| ≤ ‖a‖²` and the cell angle lies in
`[60°, 120°]`. -/
theorem two_abs_gramInner_le_of_minima {A B C : ℝ} (h : IsReducedGram A B C)
    {m₁ n₁ m₂ n₂ : ℤ} (hu : gramValue A B C m₁ n₁ = A) (hv : gramValue A B C m₂ n₂ = C)
    (hd : pairDet m₁ n₁ m₂ n₂ ≠ 0) :
    2 * |gramInner A B C m₁ n₁ m₂ n₂| ≤ A := by
  set g := gramInner A B C m₁ n₁ m₂ n₂ with hg
  have hupper : 2 * g ≤ A := by
    have hdet : pairDet m₁ n₁ (m₂ - m₁) (n₂ - n₁) ≠ 0 := by rw [pairDet_shear]; exact hd
    have hmax := le_max_gramValue_of_pairDet_ne_zero h hdet
    rw [hu, gramValue_sub, hu, hv, ← hg] at hmax
    rcases le_max_iff.mp hmax with hc | hc
    · have hAC : A = C := le_antisymm h.le hc
      have hnz : ¬(m₂ - m₁ = 0 ∧ n₂ - n₁ = 0) := by
        rintro ⟨h1, h2⟩
        exact hdet (by simp [pairDet, h1, h2])
      have := first_minimum h hnz
      rw [gramValue_sub, hu, hv, ← hg] at this
      linarith
    · linarith
  have hlower : -(2 * g) ≤ A := by
    have hdet : pairDet m₁ n₁ (m₂ + m₁) (n₂ + n₁) ≠ 0 := by rw [pairDet_shear_add]; exact hd
    have hmax := le_max_gramValue_of_pairDet_ne_zero h hdet
    rw [hu, gramValue_add, hu, hv, ← hg] at hmax
    rcases le_max_iff.mp hmax with hc | hc
    · have hAC : A = C := le_antisymm h.le hc
      have hnz : ¬(m₂ + m₁ = 0 ∧ n₂ + n₁ = 0) := by
        rintro ⟨h1, h2⟩
        exact hdet (by simp [pairDet, h1, h2])
      have := first_minimum h hnz
      rw [gramValue_add, hu, hv, ← hg] at this
      linarith
    · linarith
  rcases abs_cases g with ⟨he, -⟩ | ⟨he, -⟩ <;> rw [he] <;> linarith

/-- The Gram triple of the selected pair is itself Lagrange–Gauss reduced. -/
theorem isReducedGram_of_minima {A B C : ℝ} (h : IsReducedGram A B C)
    {m₁ n₁ m₂ n₂ : ℤ} (hu : gramValue A B C m₁ n₁ = A) (hv : gramValue A B C m₂ n₂ = C)
    (hd : pairDet m₁ n₁ m₂ n₂ ≠ 0) :
    IsReducedGram A (gramInner A B C m₁ n₁ m₂ n₂) C :=
  ⟨h.pos, h.le, two_abs_gramInner_le_of_minima h hu hv hd⟩

/-- In particular `|cos γ| ≤ 1/2`: the cell angle is between `60°` and `120°`. -/
theorem two_abs_gramInner_le_sqrt {A B C : ℝ} (h : IsReducedGram A B C)
    {m₁ n₁ m₂ n₂ : ℤ} (hu : gramValue A B C m₁ n₁ = A) (hv : gramValue A B C m₂ n₂ = C)
    (hd : pairDet m₁ n₁ m₂ n₂ ≠ 0) :
    2 * |gramInner A B C m₁ n₁ m₂ n₂| ≤ Real.sqrt (A * C) := by
  refine le_trans (two_abs_gramInner_le_of_minima h hu hv hd) ?_
  have hA := h.pos
  have : Real.sqrt (A * A) ≤ Real.sqrt (A * C) := Real.sqrt_le_sqrt (by nlinarith [h.le])
  rwa [Real.sqrt_mul_self hA.le] at this

/-- The length of the lattice vector `(m, n)`. -/
noncomputable def latticeLength (A B C : ℝ) (m n : ℤ) : ℝ :=
  Real.sqrt (gramValue A B C m n)

theorem gramValue_nonneg {A B C : ℝ} (h : IsReducedGram A B C) (m n : ℤ) :
    0 ≤ gramValue A B C m n := by
  by_cases hz : m = 0 ∧ n = 0
  · simp [gramValue, hz.1, hz.2]
  · exact le_trans h.pos.le (first_minimum h hz)

theorem latticeLength_le_iff {A B C : ℝ} (h : IsReducedGram A B C) {m₁ n₁ m₂ n₂ : ℤ} :
    latticeLength A B C m₁ n₁ ≤ latticeLength A B C m₂ n₂ ↔
      gramValue A B C m₁ n₁ ≤ gramValue A B C m₂ n₂ :=
  Real.sqrt_le_sqrt_iff (gramValue_nonneg h m₂ n₂)

/-- **The selection rule is exact.**  A pair of independent in-plane lattice
vectors that minimises the longer of the two lengths, and among those the sum of
the two lengths, is a basis of the plane lattice — so the surface cell the code
reports contains exactly one lattice point. -/
theorem abs_pairDet_eq_one_of_minimal {A B C : ℝ} (h : IsReducedGram A B C)
    {m₁ n₁ m₂ n₂ : ℤ} (hd : pairDet m₁ n₁ m₂ n₂ ≠ 0)
    (hmax : ∀ p₁ q₁ p₂ q₂ : ℤ, pairDet p₁ q₁ p₂ q₂ ≠ 0 →
      max (latticeLength A B C m₁ n₁) (latticeLength A B C m₂ n₂) ≤
        max (latticeLength A B C p₁ q₁) (latticeLength A B C p₂ q₂))
    (hsum : ∀ p₁ q₁ p₂ q₂ : ℤ, pairDet p₁ q₁ p₂ q₂ ≠ 0 →
      max (latticeLength A B C p₁ q₁) (latticeLength A B C p₂ q₂) =
          max (latticeLength A B C m₁ n₁) (latticeLength A B C m₂ n₂) →
        latticeLength A B C m₁ n₁ + latticeLength A B C m₂ n₂ ≤
          latticeLength A B C p₁ q₁ + latticeLength A B C p₂ q₂) :
    (pairDet m₁ n₁ m₂ n₂).natAbs = 1 := by
  have hAC : A ≤ C := h.le
  have hunit : pairDet 1 0 0 1 ≠ 0 := by simp [pairDet]
  have hgA : gramValue A B C 1 0 = A := by simp [gramValue]
  have hgC : gramValue A B C 0 1 = C := by simp [gramValue]
  -- the reference pair is the reduced basis itself
  have href : max (latticeLength A B C 1 0) (latticeLength A B C 0 1) = Real.sqrt C := by
    rw [latticeLength, latticeLength, hgA, hgC]
    exact max_eq_right (Real.sqrt_le_sqrt hAC)
  -- neither selected vector is zero
  have hnz₁ : ¬(m₁ = 0 ∧ n₁ = 0) := by
    rintro ⟨rfl, rfl⟩; exact hd (by simp [pairDet])
  have hnz₂ : ¬(m₂ = 0 ∧ n₂ = 0) := by
    rintro ⟨rfl, rfl⟩; exact hd (by simp [pairDet])
  have hA₁ : A ≤ gramValue A B C m₁ n₁ := first_minimum h hnz₁
  have hA₂ : A ≤ gramValue A B C m₂ n₂ := first_minimum h hnz₂
  -- the longer of the two is at most the second minimum
  have hupper := hmax 1 0 0 1 hunit
  rw [href] at hupper
  have hCpos : (0:ℝ) ≤ C := (lt_of_lt_of_le h.pos hAC).le
  have hC₁ : gramValue A B C m₁ n₁ ≤ C := by
    have := le_trans (le_max_left _ _) hupper
    rw [latticeLength] at this
    exact (Real.sqrt_le_sqrt_iff hCpos).mp this
  have hC₂ : gramValue A B C m₂ n₂ ≤ C := by
    have := le_trans (le_max_right _ _) hupper
    rw [latticeLength] at this
    exact (Real.sqrt_le_sqrt_iff hCpos).mp this
  -- and one of them attains it, because they cannot both be multiples of `e₁`
  have hsecond : gramValue A B C m₁ n₁ = C ∨ gramValue A B C m₂ n₂ = C := by
    by_cases hn₁ : n₁ = 0
    · by_cases hn₂ : n₂ = 0
      · exact absurd (by simp [pairDet, hn₁, hn₂]) hd
      · exact Or.inr (le_antisymm hC₂ (second_minimum h hn₂))
    · exact Or.inl (le_antisymm hC₁ (second_minimum h hn₁))
  have hmaxeq : max (latticeLength A B C m₁ n₁) (latticeLength A B C m₂ n₂) = Real.sqrt C := by
    refine le_antisymm hupper ?_
    rcases hsecond with hc | hc
    · exact le_trans (le_of_eq (by rw [latticeLength, hc])) (le_max_left _ _)
    · exact le_trans (le_of_eq (by rw [latticeLength, hc])) (le_max_right _ _)
  have htotal := hsum 1 0 0 1 hunit (by rw [href, hmaxeq])
  simp only [latticeLength, hgA, hgC] at htotal
  -- the shorter of the two is then the first minimum
  have key : (gramValue A B C m₁ n₁ = A ∧ gramValue A B C m₂ n₂ = C) ∨
      (gramValue A B C m₁ n₁ = C ∧ gramValue A B C m₂ n₂ = A) := by
    rcases hsecond with hc | hc
    · refine Or.inr ⟨hc, le_antisymm ?_ hA₂⟩
      have h1 : Real.sqrt (gramValue A B C m₁ n₁) = Real.sqrt C := by rw [hc]
      rw [h1] at htotal
      have : Real.sqrt (gramValue A B C m₂ n₂) ≤ Real.sqrt A := by linarith
      exact (Real.sqrt_le_sqrt_iff h.pos.le).mp this
    · refine Or.inl ⟨le_antisymm ?_ hA₁, hc⟩
      have h2 : Real.sqrt (gramValue A B C m₂ n₂) = Real.sqrt C := by rw [hc]
      rw [h2] at htotal
      have : Real.sqrt (gramValue A B C m₁ n₁) ≤ Real.sqrt A := by linarith
      exact (Real.sqrt_le_sqrt_iff h.pos.le).mp this
  rcases key with ⟨hu, hv⟩ | ⟨hu, hv⟩
  · exact abs_pairDet_eq_one_of_minima h hu hv hd
  · have hswap : pairDet m₂ n₂ m₁ n₁ = -pairDet m₁ n₁ m₂ n₂ := by
      simp only [pairDet]; ring
    have hd' : pairDet m₂ n₂ m₁ n₁ ≠ 0 := by rw [hswap]; simpa using hd
    have := abs_pairDet_eq_one_of_minima h hv hu hd'
    rwa [hswap, Int.natAbs_neg] at this

/-- **A reduced cell can only be `60°` or sharper when it is hexagonal.**  In
that case the two lengths are equal and the angle is exactly `60°`. -/
theorem hexagonal_of_cos_ge_half {A B C : ℝ} (h : IsReducedGram A B C)
    (hcos : Real.sqrt (A * C) ≤ 2 * B) : C = A ∧ B = A / 2 := by
  have hA := h.pos
  have hC : 0 < C := lt_of_lt_of_le hA h.le
  have hBle : 2 * B ≤ A := by linarith [le_abs_self B, h.cross]
  have hsqrtA : Real.sqrt (A * A) = A := Real.sqrt_mul_self hA.le
  have hmono : Real.sqrt (A * A) ≤ Real.sqrt (A * C) :=
    Real.sqrt_le_sqrt (by nlinarith [h.le])
  rw [hsqrtA] at hmono
  have hAeq : 2 * B = A := le_antisymm hBle (le_trans hmono hcos)
  have hACeq : Real.sqrt (A * C) = A := le_antisymm (by linarith) hmono
  have hCA : A * C = A * A := by
    have hsq := Real.sq_sqrt (by positivity : (0:ℝ) ≤ A * C)
    rw [hACeq] at hsq
    nlinarith
  exact ⟨by nlinarith, by linarith⟩

/-- **The `120°` convention.**  On a hexagonal reduced cell, `(a, b - a)` has the
same two lengths and its angle is `120°`: the cosine `-1/2` of
`Cellstine.gramInner` against the product of the lengths. -/
theorem shear_gram_of_hexagonal {A B C : ℝ} (h : IsReducedGram A B C)
    (hcos : Real.sqrt (A * C) ≤ 2 * B) :
    gramValue A B C 1 0 = A ∧ gramValue A B C (-1) 1 = A ∧
      gramInner A B C 1 0 (-1) 1 = -(A / 2) := by
  obtain ⟨hCA, hBA⟩ := hexagonal_of_cos_ge_half h hcos
  refine ⟨by simp [gramValue], ?_, ?_⟩
  · simp [gramValue, hCA, hBA]; ring
  · simp [gramInner, hBA]; ring

end Cellstine
