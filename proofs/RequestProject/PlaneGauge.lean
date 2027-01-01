import Mathlib
import RequestProject.LagrangeGauss

/-!
# The gauge freedom left in a reduced plane basis

Folding a layer onto its primitive in-plane cell (`core/symmetry3d.py`,
`planar_translation_basis`) ends with a Lagrange–Gauss reduction, and reduction
does not determine the basis: `(u, v)`, `(-u, -v)`, `(v, -u)` and, for a
hexagonal lattice, six pairs built from the six shortest vectors are all reduced
and all right handed.  They describe the same lattice, so each is a correct
answer, but the *matrices* a moiré search reports are written in whichever one
comes out, so two files holding the same layer — one primitive, one a `2 × 1`
supercell — reported candidate lists that could not be compared row by row.

`core/symmetry3d.py::_canonical_planar_gauge` therefore chooses: it enumerates
the unimodular rewritings of the reduced pair with coefficients in `[-2, 2]`,
keeps the reduced right-handed ones, and picks one by a rule that never looks at
the input.  Two facts make that a canonical choice, and both are proved here.

## Main results

* `Cellstine.Gauge.abs_entries_le_one` — two reduced bases of one plane lattice
  differ by an integer matrix all of whose entries are `-1`, `0` or `1`, so the
  `[-2, 2]` box the implementation enumerates misses no reduced basis.
* `Cellstine.Gauge.gaugeOrbit_eq_of_det_one` — the set of candidates is the same
  set whichever member of it the reduction happened to return, so any selection
  rule applied to it depends on the lattice alone.
* `Cellstine.Gauge.selection_eq_of_det_one` — spelled out for an arbitrary
  selection rule.

The supporting steps are `Cellstine.Gauge.abs_le_one_of_gramValue_le_first`
(a vector no longer than the first basis vector has coefficients in `{-1, 0, 1}`)
and `Cellstine.Gauge.abs_le_one_of_gramValue_le_second` (a vector no longer than
the second basis vector has a second coefficient in `{-1, 0, 1}`).
-/

namespace Cellstine.Gauge

open Matrix

/-- The inner product of the lattice vectors `m b₁ + n b₂` and `m' b₁ + n' b₂`,
in the Gram coordinates `A = b₁ · b₁`, `B = b₁ · b₂`, `C = b₂ · b₂`. -/
def gramInner (A B C : ℝ) (m n m' n' : ℤ) : ℝ :=
  (m : ℝ) * (m' : ℝ) * A + ((m : ℝ) * (n' : ℝ) + (n : ℝ) * (m' : ℝ)) * B
    + (n : ℝ) * (n' : ℝ) * C

@[simp] theorem gramInner_self (A B C : ℝ) (m n : ℤ) :
    gramInner A B C m n m n = gramValue A B C m n := by
  simp only [gramInner, gramValue]; ring

/-- A lower bound on `gramValue` that keeps only the reduction inequalities. -/
theorem gramValue_lower_bound {A B C : ℝ} (h : IsReducedGram A B C) (m n : ℤ) :
    (m : ℝ) ^ 2 * A - |(m : ℝ)| * |(n : ℝ)| * A + (n : ℝ) ^ 2 * C
      ≤ gramValue A B C m n := by
  have hcross : -(|(m : ℝ)| * |(n : ℝ)| * A) ≤ 2 * (m : ℝ) * (n : ℝ) * B := by
    have h1 : |2 * (m : ℝ) * (n : ℝ) * B| = |(m : ℝ)| * |(n : ℝ)| * (2 * |B|) := by
      rw [abs_mul, abs_mul, abs_mul]
      simp
      ring
    have h2 : |2 * (m : ℝ) * (n : ℝ) * B| ≤ |(m : ℝ)| * |(n : ℝ)| * A := by
      rw [h1]
      exact mul_le_mul_of_nonneg_left h.cross
        (mul_nonneg (abs_nonneg _) (abs_nonneg _))
    linarith [neg_abs_le (2 * (m : ℝ) * (n : ℝ) * B), h2]
  simp only [gramValue]
  linarith

/-- **A shortest vector has coefficients in `{-1, 0, 1}`.**  If `m b₁ + n b₂` is
no longer than `b₁` in a reduced basis then `|m| ≤ 1` and `|n| ≤ 1`. -/
theorem abs_le_one_of_gramValue_le_first {A B C : ℝ} (h : IsReducedGram A B C) {m n : ℤ}
    (hle : gramValue A B C m n ≤ A) : |m| ≤ 1 ∧ |n| ≤ 1 := by
  have hA := h.pos
  have hlow := gramValue_lower_bound h m n
  set u : ℝ := |(m : ℝ)| with hu
  set v : ℝ := |(n : ℝ)| with hv
  have husq : u ^ 2 = (m : ℝ) ^ 2 := sq_abs _
  have hvsq : v ^ 2 = (n : ℝ) ^ 2 := sq_abs _
  have hCA : (n : ℝ) ^ 2 * A ≤ (n : ℝ) ^ 2 * C :=
    mul_le_mul_of_nonneg_left h.le (sq_nonneg _)
  -- `A (m² - |m||n| + n²) ≤ A`, and `2 (m² - |m||n| + n²) ≥ m² + n²`.
  have hshape : A * (u ^ 2 - u * v + v ^ 2) ≤ A := by nlinarith
  have hsum : u ^ 2 + v ^ 2 ≤ 2 := by nlinarith [sq_nonneg (u - v), sq_nonneg (u + v)]
  have hm : (m : ℝ) ^ 2 ≤ 2 := by nlinarith [sq_nonneg v]
  have hn : (n : ℝ) ^ 2 ≤ 2 := by nlinarith [sq_nonneg u]
  constructor
  · by_contra hcon
    have h2 : 2 ≤ |m| := by omega
    have : (2 : ℝ) ≤ |(m : ℝ)| := by
      have : ((2 : ℤ) : ℝ) ≤ ((|m| : ℤ) : ℝ) := Int.cast_le.mpr h2
      simpa [Int.cast_abs] using this
    nlinarith [sq_abs ((m : ℝ))]
  · by_contra hcon
    have h2 : 2 ≤ |n| := by omega
    have : (2 : ℝ) ≤ |(n : ℝ)| := by
      have : ((2 : ℤ) : ℝ) ≤ ((|n| : ℤ) : ℝ) := Int.cast_le.mpr h2
      simpa [Int.cast_abs] using this
    nlinarith [sq_abs ((n : ℝ))]

/-- **A second-shortest vector has second coefficient in `{-1, 0, 1}`.**  If
`m b₁ + n b₂` is no longer than `b₂` in a reduced basis then `|n| ≤ 1`. -/
theorem abs_le_one_of_gramValue_le_second {A B C : ℝ} (h : IsReducedGram A B C) {m n : ℤ}
    (hle : gramValue A B C m n ≤ C) : |n| ≤ 1 := by
  by_contra hcon
  have h2 : 2 ≤ |n| := by omega
  have hA := h.pos
  have hAC := h.le
  have hlow := gramValue_lower_bound h m n
  set u : ℝ := |(m : ℝ)| with hu
  set v : ℝ := |(n : ℝ)| with hv
  have hu0 : 0 ≤ u := abs_nonneg _
  have husq : u ^ 2 = (m : ℝ) ^ 2 := sq_abs _
  have hvsq : v ^ 2 = (n : ℝ) ^ 2 := sq_abs _
  have hv2 : (2 : ℝ) ≤ v := by
    rw [hv, ← Int.cast_abs]
    exact_mod_cast h2
  have hC : 0 < C := lt_of_lt_of_le hA hAC
  -- The two coefficients are integers, so `|m| ≤ |n| - 1` or `|n| ≤ |m|`.
  have hv0 : (0 : ℝ) ≤ v := by linarith
  have hlow' : u ^ 2 * A - u * v * A + v ^ 2 * C ≤ gramValue A B C m n := by
    rw [husq, hvsq]; exact hlow
  have huv : 0 ≤ u * v := mul_nonneg hu0 hv0
  have hUV : u * v * A ≤ u * v * C := mul_le_mul_of_nonneg_left hAC huv
  by_cases hcase : |m| ≤ |n| - 1
  · -- `C |n| (|n| - |m|) ≥ 2 C` already exceeds `C`.
    have hstep : u ≤ v - 1 := by
      rw [hu, hv, ← Int.cast_abs, ← Int.cast_abs]
      exact_mod_cast hcase
    have hid : v ^ 2 * C - u * v * C = C * (v * (v - u)) := by ring
    have hprod : 2 ≤ v * (v - u) := by
      nlinarith [mul_nonneg hv0 (by linarith : (0 : ℝ) ≤ v - u - 1)]
    have hCv : 2 * C ≤ C * (v * (v - u)) := by
      nlinarith [mul_le_mul_of_nonneg_left hprod hC.le]
    have huA : 0 ≤ u ^ 2 * A := by positivity
    linarith
  · -- `|n| ≤ |m|`: the first two terms are already nonnegative and `C n² ≥ 4 C`.
    have hstep : v ≤ u := by
      rw [hu, hv, ← Int.cast_abs, ← Int.cast_abs]
      have : |n| ≤ |m| := by omega
      exact_mod_cast this
    have hid : u ^ 2 * A - u * v * A = A * (u * (u - v)) := by ring
    have h0 : 0 ≤ A * (u * (u - v)) :=
      mul_nonneg hA.le (mul_nonneg hu0 (by linarith))
    have hsq : (4 : ℝ) ≤ v ^ 2 := by nlinarith
    have h4 : 4 * C ≤ v ^ 2 * C := mul_le_mul_of_nonneg_right hsq hC.le
    linarith

/-- With a first row `(ε, 0)` and a second row `(m, n)`, the reduction condition
on the *new* basis bounds `m` as well. -/
theorem abs_le_one_of_reduced_second {A B C : ℝ} (h : IsReducedGram A B C) {m n : ℤ}
    (hn : |n| ≤ 1) (hred : 2 * |gramInner A B C 1 0 m n| ≤ gramValue A B C 1 0) :
    |m| ≤ 1 := by
  have hA := h.pos
  have hB := h.cross
  have hvalue : gramValue A B C 1 0 = A := by simp [gramValue]
  have hinner : gramInner A B C 1 0 m n = (m : ℝ) * A + (n : ℝ) * B := by
    simp only [gramInner]; push_cast; ring
  rw [hvalue, hinner] at hred
  have hnabs : |(n : ℝ)| ≤ 1 := by
    rw [← Int.cast_abs]
    exact_mod_cast hn
  have htri : |(m : ℝ) * A| ≤ |(m : ℝ) * A + (n : ℝ) * B| + |(n : ℝ) * B| := by
    calc |(m : ℝ) * A| = |((m : ℝ) * A + (n : ℝ) * B) + -((n : ℝ) * B)| := by ring_nf
      _ ≤ |(m : ℝ) * A + (n : ℝ) * B| + |-((n : ℝ) * B)| := abs_add_le _ _
      _ = |(m : ℝ) * A + (n : ℝ) * B| + |(n : ℝ) * B| := by rw [abs_neg]
  rw [abs_mul, abs_mul, abs_of_pos hA] at htri
  have hnb : |(n : ℝ)| * |B| ≤ |B| := by
    nlinarith [abs_nonneg B, abs_nonneg ((n : ℝ))]
  have : |(m : ℝ)| ≤ 1 := by nlinarith [abs_nonneg ((m : ℝ))]
  by_contra hcon
  have h2 : 2 ≤ |m| := by omega
  have hcast : (2 : ℝ) ≤ |(m : ℝ)| := by
    rw [← Int.cast_abs]
    exact_mod_cast h2
  linarith

/-- The change of basis between two reduced bases of one plane lattice, written
in the Gram coordinates of the first: the new rows are `(p, q)` and `(r, s)`,
the new basis is reduced, and it is a basis (`|ps - qr| = 1`). -/
structure IsGaugeChange (A B C : ℝ) (p q r s : ℤ) : Prop where
  /-- The two bases span the same lattice. -/
  unimodular : p * s - q * r = 1 ∨ p * s - q * r = -1
  /-- The new first vector is no longer than the old one; being a basis of the
  same lattice it cannot be shorter either. -/
  first : gramValue A B C p q ≤ A
  /-- The new second vector is no longer than the old one. -/
  second : gramValue A B C r s ≤ C
  /-- The new basis is itself Lagrange–Gauss reduced. -/
  reduced : 2 * |gramInner A B C p q r s| ≤ gramValue A B C p q

/-- **Two reduced bases of one plane lattice differ by entries in `{-1, 0, 1}`.**
So the `[-2, 2]` box `_canonical_planar_gauge` enumerates contains every reduced
rewriting of the pair, and the selection is made over the complete set. -/
theorem abs_entries_le_one {A B C : ℝ} (h : IsReducedGram A B C) {p q r s : ℤ}
    (hg : IsGaugeChange A B C p q r s) :
    |p| ≤ 1 ∧ |q| ≤ 1 ∧ |r| ≤ 1 ∧ |s| ≤ 1 := by
  obtain ⟨hp, hq⟩ := abs_le_one_of_gramValue_le_first h hg.first
  have hs := abs_le_one_of_gramValue_le_second h hg.second
  refine ⟨hp, hq, ?_, hs⟩
  -- `r` is pinned by the determinant unless `q = 0`, where the new reduction
  -- condition pins it instead.
  rcases eq_or_ne s 0 with hs0 | hs0
  · -- `p s - q r = ±1` with `s = 0` forces `|q| = |r| = 1`.
    subst hs0
    have hdvd : r ∣ 1 := by
      rcases hg.unimodular with hdet | hdet
      · exact ⟨-q, by linarith [hdet]⟩
      · exact ⟨q, by linarith [hdet]⟩
    rcases Int.isUnit_iff.mp (isUnit_of_dvd_one hdvd) with hr | hr <;> simp [hr]
  · have hsrange := abs_le.mp hs
    have hsabs : |s| = 1 := by
      rcases lt_or_gt_of_ne hs0 with hneg | hpos
      · have : s = -1 := by omega
        simp [this]
      · have : s = 1 := by omega
        simp [this]
    -- `gramValue A B C r s = C` and `|s| = 1` give `r (r A + 2 s B) = 0`.
    have hge : C ≤ gramValue A B C r s := second_minimum h (by omega)
    have heq : gramValue A B C r s = C := le_antisymm hg.second hge
    have hsabs' : |(s : ℝ)| = 1 := by
      rw [← Int.cast_abs, hsabs]
      norm_num
    have hs2 : (s : ℝ) ^ 2 = 1 := by
      nlinarith [sq_abs ((s : ℝ))]
    have hzero : (r : ℝ) * ((r : ℝ) * A + 2 * (s : ℝ) * B) = 0 := by
      simp only [gramValue] at heq
      linear_combination heq - C * hs2
    rcases mul_eq_zero.mp hzero with hr | hrest
    · have : r = 0 := by exact_mod_cast hr
      simp [this]
    · -- `|r| A = 2 |s B| ≤ A`, so `|r| ≤ 1`.
      have hA := h.pos
      have hB := h.cross
      have hrA : |(r : ℝ)| * A = 2 * |B| := by
        have h1 : (r : ℝ) * A = -(2 * (s : ℝ) * B) := by linarith
        have := congrArg abs h1
        rw [abs_mul, abs_neg, abs_mul, abs_mul, hsabs'] at this
        simpa [abs_of_pos hA] using this
      have : |(r : ℝ)| ≤ 1 := by nlinarith
      by_contra hcon
      have h2 : 2 ≤ |r| := by omega
      have hcast : (2 : ℝ) ≤ |(r : ℝ)| := by
        rw [← Int.cast_abs]
        exact_mod_cast h2
      linarith

/-- The bound is not vacuous: a hexagonal lattice (`A = C = 1`, `B = -1/2`) does
have a second reduced basis, `(b₁ + b₂, -b₁)`, and the freedom the gauge fixing
removes is exactly this. -/
theorem hexagonal_isGaugeChange : IsGaugeChange 1 (-(1 / 2)) 1 1 1 (-1) 0 := by
  refine ⟨Or.inl (by norm_num), ?_, ?_, ?_⟩ <;>
    norm_num [gramValue, gramInner]

theorem hexagonal_isReducedGram : IsReducedGram 1 (-(1 / 2)) 1 :=
  ⟨by norm_num, by norm_num, by norm_num⟩

/-- The candidates the gauge fixing chooses from: every unimodular,
orientation-preserving rewriting of a basis. -/
def gaugeOrbit (M : Matrix (Fin 2) (Fin 2) ℤ) : Set (Matrix (Fin 2) (Fin 2) ℤ) :=
  {N | ∃ T : Matrix (Fin 2) (Fin 2) ℤ, T.det = 1 ∧ N = T * M}

theorem self_mem_gaugeOrbit (M : Matrix (Fin 2) (Fin 2) ℤ) : M ∈ gaugeOrbit M :=
  ⟨1, by simp, by simp⟩

/-- **The candidate set does not depend on which basis the reduction returned.**
Rewriting the basis by any orientation-preserving unimodular `T` leaves the set
of candidates exactly as it was. -/
theorem gaugeOrbit_eq_of_det_one {T M : Matrix (Fin 2) (Fin 2) ℤ} (hT : T.det = 1) :
    gaugeOrbit (T * M) = gaugeOrbit M := by
  ext N
  constructor
  · rintro ⟨S, hS, rfl⟩
    exact ⟨S * T, by simp [Matrix.det_mul, hS, hT], by rw [Matrix.mul_assoc]⟩
  · rintro ⟨S, hS, rfl⟩
    refine ⟨S * T.adjugate, ?_, ?_⟩
    · have : (T.adjugate).det = 1 := by
        rw [Matrix.det_adjugate, hT, one_pow]
      simp [Matrix.det_mul, hS, this]
    · rw [Matrix.mul_assoc, ← Matrix.mul_assoc T.adjugate, Matrix.adjugate_mul, hT]
      simp

/-- Consequently *any* selection rule applied to the candidate set returns the
same basis for every rewriting of the input: the folded cell is a function of
the lattice, not of the file the layer arrived in. -/
theorem selection_eq_of_det_one (select : Set (Matrix (Fin 2) (Fin 2) ℤ) → Matrix (Fin 2) (Fin 2) ℤ)
    {T M : Matrix (Fin 2) (Fin 2) ℤ} (hT : T.det = 1) :
    select (gaugeOrbit (T * M)) = select (gaugeOrbit M) :=
  congrArg select (gaugeOrbit_eq_of_det_one hT)

/-- Every candidate spans the same lattice as the basis it came from. -/
theorem gaugeOrbit_det_eq {M N : Matrix (Fin 2) (Fin 2) ℤ} (hN : N ∈ gaugeOrbit M) :
    N.det = M.det := by
  obtain ⟨T, hT, rfl⟩ := hN
  simp [Matrix.det_mul, hT]

end Cellstine.Gauge
