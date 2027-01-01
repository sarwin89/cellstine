import Mathlib
import RequestProject.MatchAngle

/-!
# When one cell accounts for a whole group of matches

`_lone_lattices` in `moire/search/gram_matches.py` takes the two shortest independent matches
`(v₁, w₁)`, `(v₂, w₂)` of a group and tests, in integers, whether every other match of the group
is an integer combination of them.  If so it reports that one cell and never pairs the rest.

* `Cellstine.test_iff_exists_combination` — the integer test is exact.
* `Cellstine.exists_unimodular_of_settled` — every primitive cell whose edges lie in such a
  group is the cell of the two generators, written in another basis.
* `Cellstine.accepted_of_accepted_mul` — and it passes the strain test only if the generators
  do, so nothing is lost by testing those.
* `Cellstine.isUnit_of_dvd_column` — an edge divisible by `d > 1` in both layers never belongs
  to a primitive cell, which is the filter applied before matches are paired.
* `Cellstine.isPrimitivePair_of_minors` — a coincidence index of one, as the code computes it
  from the `2 × 2` minors, means primitive.
-/

namespace Cellstine

open Matrix

/-- The signed area of two integer vectors. -/
def cross (u v : Fin 2 → ℤ) : ℤ := u 0 * v 1 - u 1 * v 0

theorem cross_smul_eq (v v₁ v₂ : Fin 2 → ℤ) (i : Fin 2) :
    cross v₁ v₂ * v i = cross v v₂ * v₁ i + cross v₁ v * v₂ i := by
  fin_cases i <;> simp [cross] <;> ring

/-- The integer test evaluated on a match `(v, w)`. -/
def PassesTest (v₁ w₁ v₂ w₂ v w : Fin 2 → ℤ) : Prop :=
  cross v₁ v₂ ∣ cross v v₂ ∧ cross v₁ v₂ ∣ cross v₁ v ∧
    ∀ i, cross v v₂ * w₁ i + cross v₁ v * w₂ i = cross v₁ v₂ * w i

/-- **The integer test is exact**: it passes precisely for the integer combinations of the two
generating matches. -/
theorem test_iff_exists_combination {v₁ w₁ v₂ w₂ v w : Fin 2 → ℤ} (hD : cross v₁ v₂ ≠ 0) :
    PassesTest v₁ w₁ v₂ w₂ v w ↔
      ∃ x y : ℤ, (∀ i, v i = v₁ i * x + v₂ i * y) ∧ ∀ i, w i = w₁ i * x + w₂ i * y := by
  constructor
  · rintro ⟨⟨x, hx⟩, ⟨y, hy⟩, hw⟩
    refine ⟨x, y, fun i => mul_left_cancel₀ hD ?_, fun i => mul_left_cancel₀ hD ?_⟩
    · rw [cross_smul_eq, hx, hy]; ring
    · rw [← hw, hx, hy]; ring
  · rintro ⟨x, y, hv, hw⟩
    have hx : cross v v₂ = cross v₁ v₂ * x := by simp only [cross, hv]; ring
    have hy : cross v₁ v = cross v₁ v₂ * y := by simp only [cross, hv]; ring
    exact ⟨⟨x, hx⟩, ⟨y, hy⟩, fun i => by rw [hx, hy, hw]; ring⟩

/-- A pair of supercells is primitive when it is not a repeat of a smaller common cell. -/
def IsPrimitivePair (M N : Matrix (Fin 2) (Fin 2) ℤ) : Prop :=
  ∀ M' N' K : Matrix (Fin 2) (Fin 2) ℤ, M = M' * K → N = N' * K → IsUnit K.det

/-- **A settled group holds one primitive cell.**  If both edges of a primitive cell `(M, N)`
pass the test against `(M₀, N₀)`, the two cells differ by a change of basis only. -/
theorem exists_unimodular_of_settled {M N M₀ N₀ : Matrix (Fin 2) (Fin 2) ℤ}
    (hD : cross (M₀.col 0) (M₀.col 1) ≠ 0) (hprim : IsPrimitivePair M N)
    (h : ∀ j, PassesTest (M₀.col 0) (N₀.col 0) (M₀.col 1) (N₀.col 1) (M.col j) (N.col j)) :
    ∃ K : Matrix (Fin 2) (Fin 2) ℤ, IsUnit K.det ∧ M = M₀ * K ∧ N = N₀ * K := by
  choose x y hv hw using fun j => (test_iff_exists_combination hD).1 (h j)
  have hM : M = M₀ * !![x 0, x 1; y 0, y 1] := by
    ext i j
    have := hv j i
    fin_cases j <;> simpa [Matrix.mul_apply, Fin.sum_univ_two, Matrix.col_apply] using this
  have hN : N = N₀ * !![x 0, x 1; y 0, y 1] := by
    ext i j
    have := hw j i
    fin_cases j <;> simpa [Matrix.mul_apply, Fin.sum_univ_two, Matrix.col_apply] using this
  exact ⟨_, hprim M₀ N₀ _ hM hN, hM, hN⟩

/-- The strain test does not depend on the basis the shared cell is written in. -/
theorem accepted_of_accepted_mul {X Y K : Matrix (Fin 2) (Fin 2) ℝ} {lo hi : ℝ}
    (hK : IsUnit K.det) (h : Accepted (X * K) (Y * K) lo hi) : Accepted X Y lo hi := by
  intro x
  have := h (K⁻¹ *ᵥ x)
  rwa [gramForm_mul, gramForm_mul, Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ hK,
    Matrix.one_mulVec] at this

/-- A common divisor of one edge in both layers divides the coincidence index. -/
theorem isUnit_of_dvd_column {M N : Matrix (Fin 2) (Fin 2) ℤ} (hprim : IsPrimitivePair M N)
    {d : ℤ} (hM : ∀ i, d ∣ M i 0) (hN : ∀ i, d ∣ N i 0) : IsUnit d := by
  choose m hm using hM
  choose n hn using hN
  have h := hprim !![m 0, M 0 1; m 1, M 1 1] !![n 0, N 0 1; n 1, N 1 1] !![d, 0; 0, 1] ?_ ?_
  · simpa [Matrix.det_fin_two] using h
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two, hm, mul_comm]
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two, hn, mul_comm]

/-- The `2 × 2` minor of rows `r` and `s`. -/
def rowMinor (r s : Fin 2 → ℤ) : ℤ := r 0 * s 1 - r 1 * s 0

theorem rowMinor_mul (A B K : Matrix (Fin 2) (Fin 2) ℤ) (i j : Fin 2) :
    rowMinor ((A * K) i) ((B * K) j) = rowMinor (A i) (B j) * K.det := by
  simp only [rowMinor, Matrix.mul_apply, Fin.sum_univ_two, Matrix.det_fin_two]
  ring

/-- If only units divide all six minors of the stacked matrices, the pair is primitive. -/
theorem isPrimitivePair_of_minors {M N : Matrix (Fin 2) (Fin 2) ℤ}
    (h : ∀ d : ℤ, d ∣ M.det → d ∣ N.det → (∀ i j, d ∣ rowMinor (M i) (N j)) → IsUnit d) :
    IsPrimitivePair M N := by
  rintro M' N' K rfl rfl
  refine h _ ?_ ?_ fun i j => ?_
  · rw [Matrix.det_mul]; exact dvd_mul_left _ _
  · rw [Matrix.det_mul]; exact dvd_mul_left _ _
  · rw [rowMinor_mul]; exact dvd_mul_left _ _

end Cellstine
