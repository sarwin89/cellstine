import Mathlib
import RequestProject.LoneLattice
import RequestProject.MatchSelection

/-!
# The match search loses no cell

This file puts the pieces together for the bilayer search of version 3.2.0
(`matched_pairs` in `moire/search/gram_matches.py`).  `A` and `B` are the Cartesian bases of the
two layers, `(M, N)` an integer supercell pair, and `lo`, `hi` the band of squared stretches the
strain budgets allow.

* `Cellstine.edge_is_match` — every edge of an accepted cell is a match: the lengths of its two
  versions agree within the band.
* `Cellstine.exists_listed_near` — the list of angles the search sorts contains both edges at
  places no further apart than the spread, so they fall in one group.
* `Cellstine.settled_group_complete` — if that group passed the integer test, the one cell
  reported for it is the accepted cell in another basis, and it is accepted itself.
* `Cellstine.accepted_rotate_iff` — a rotation shared by the two layers keeps a cell accepted.

Groups that fail the test are paired directly, so together these say that every primitive cell
within the budgets is found.  The statements are about exact real numbers and integers; the
program works with rounded numbers and widens each bound slightly.
-/

namespace Cellstine

open Matrix

/-- An integer matrix as a real one. -/
def toReal (M : Matrix (Fin 2) (Fin 2) ℤ) : Matrix (Fin 2) (Fin 2) ℝ := M.map (Int.cast)

theorem toReal_mul (M K : Matrix (Fin 2) (Fin 2) ℤ) : toReal (M * K) = toReal M * toReal K :=
  Matrix.map_mul (f := Int.castRingHom ℝ)

theorem det_toReal (M : Matrix (Fin 2) (Fin 2) ℤ) : (toReal M).det = (M.det : ℝ) := by
  simp [toReal, Matrix.det_fin_two]

/-- The places an angle takes in the sorted list: its value in `[-π, π]`, and once more on the
other side if it is within `δ` of a half turn. -/
def Listed (δ : ℝ) (θ : Real.Angle) (φ : ℝ) : Prop :=
  ∃ a : ℝ, |a| ≤ Real.pi ∧ (a : Real.Angle) = θ ∧
    (φ = a ∨ (Real.pi - δ ≤ a ∧ φ = a - 2 * Real.pi) ∨
      (a ≤ -(Real.pi - δ) ∧ φ = a + 2 * Real.pi))

theorem two_mul_halfSpread_lt (lo hi : ℝ) : 2 * halfSpread lo hi < 2 * Real.pi := by
  have := Real.arcsin_le_pi_div_two ((√(hi / lo) - 1) / (√(hi / lo) + 1))
  have := Real.pi_pos
  unfold halfSpread
  linarith

/-- **Every edge of an accepted cell is a match.** -/
theorem edge_is_match {X Y : Matrix (Fin 2) (Fin 2) ℝ} {lo hi : ℝ} (h : Accepted X Y lo hi)
    (x : Fin 2 → ℝ) :
    lo * ‖plane (X *ᵥ x)‖ ^ 2 ≤ ‖plane (Y *ᵥ x)‖ ^ 2 ∧
      ‖plane (Y *ᵥ x)‖ ^ 2 ≤ hi * ‖plane (X *ᵥ x)‖ ^ 2 := by
  have := h x
  rwa [gramForm_eq_norm_sq, gramForm_eq_norm_sq] at this

/-- **The two edges of an accepted cell fall in one group.** -/
theorem exists_listed_near {X Y : Matrix (Fin 2) (Fin 2) ℝ} {lo hi : ℝ} (hlo : 0 < lo)
    (hX : 0 < X.det) (hY : 0 < Y.det) (h : Accepted X Y lo hi) {x y : Fin 2 → ℝ}
    (hx : x ≠ 0) (hy : y ≠ 0) :
    ∃ φ ψ : ℝ, Listed (2 * halfSpread lo hi) (matchAngle (X *ᵥ x) (Y *ᵥ x)) φ ∧
      Listed (2 * halfSpread lo hi) (matchAngle (X *ᵥ y) (Y *ᵥ y)) ψ ∧
      |φ - ψ| ≤ 2 * halfSpread lo hi := by
  have hnear := norm_matchAngle_cell_le hlo hX hY h hx hy
  have ha := Complex.abs_arg_le_pi (plane (Y *ᵥ x) / plane (X *ᵥ x))
  have hb := Complex.abs_arg_le_pi (plane (Y *ᵥ y) / plane (X *ᵥ y))
  have hψ : Listed (2 * halfSpread lo hi) (matchAngle (X *ᵥ y) (Y *ᵥ y))
      (plane (Y *ᵥ y) / plane (X *ᵥ y)).arg := ⟨_, hb, rfl, Or.inl rfl⟩
  rcases exists_shifted_near ha hb (two_mul_halfSpread_lt lo hi) hnear with h1 | h1 | h1
  · exact ⟨_, _, ⟨_, ha, rfl, Or.inl rfl⟩, hψ, h1⟩
  · exact ⟨_, _, ⟨_, ha, rfl, Or.inr (Or.inl ⟨h1.1, rfl⟩)⟩, hψ, h1.2⟩
  · exact ⟨_, _, ⟨_, ha, rfl, Or.inr (Or.inr ⟨h1.1, rfl⟩)⟩, hψ, h1.2⟩

/-- **A settled group is complete.**  If both edges of an accepted primitive cell pass the integer
test against the generators `(M₀, N₀)`, that cell is `(M₀, N₀)` in another basis, and the strain
test on `(M₀, N₀)` succeeds. -/
theorem settled_group_complete {A B : Matrix (Fin 2) (Fin 2) ℝ} {lo hi : ℝ}
    {M N M₀ N₀ : Matrix (Fin 2) (Fin 2) ℤ} (hD : cross (M₀.col 0) (M₀.col 1) ≠ 0)
    (hprim : IsPrimitivePair M N)
    (htest : ∀ j, PassesTest (M₀.col 0) (N₀.col 0) (M₀.col 1) (N₀.col 1) (M.col j) (N.col j))
    (h : Accepted (A * toReal M) (B * toReal N) lo hi) :
    (∃ K : Matrix (Fin 2) (Fin 2) ℤ, IsUnit K.det ∧ M = M₀ * K ∧ N = N₀ * K) ∧
      Accepted (A * toReal M₀) (B * toReal N₀) lo hi := by
  obtain ⟨K, hK, rfl, rfl⟩ := exists_unimodular_of_settled hD hprim htest
  refine ⟨⟨K, hK, rfl, rfl⟩, accepted_of_accepted_mul (K := toReal K) ?_ ?_⟩
  · rw [det_toReal]
    exact hK.map (Int.castRingHom ℝ)
  · rwa [Matrix.mul_assoc, Matrix.mul_assoc, ← toReal_mul, ← toReal_mul]

theorem gramForm_rotation_mul (θ : ℝ) (X : Matrix (Fin 2) (Fin 2) ℝ) (x : Fin 2 → ℝ) :
    gramForm (rotation θ * X) x = gramForm X x := by
  rw [gramForm_eq_dotProduct, gramForm_eq_dotProduct, Matrix.transpose_mul, Matrix.mul_assoc,
    ← Matrix.mul_assoc (rotation θ)ᵀ, rotation_transpose_mul_self, Matrix.one_mul]

/-- A rotation shared by the two layers keeps a cell accepted, so its first edge may be taken from
one representative of each orbit. -/
theorem accepted_rotate_iff (θ : ℝ) (X Y : Matrix (Fin 2) (Fin 2) ℝ) (lo hi : ℝ) :
    Accepted (rotation θ * X) (rotation θ * Y) lo hi ↔ Accepted X Y lo hi := by
  simp only [Accepted, gramForm_rotation_mul]

end Cellstine
