import Mathlib

/-!
# Miller planes, surface cells, and interplanar spacing

`interface surface` builds a slab by choosing two crystal translations that lie
in the `(h k l)` plane, a third translation that steps from one plane to the
next, and then stacking the requested number of levels.  The statements below
are the mathematics that step relies on.

## Main results

* `Cellstine.exists_dotProduct_eq_one_iff_gcd_eq_one` — the lattice meets every
  integer level of `(h k l)` exactly when the indices are coprime, which is why
  the engine reduces the requested indices by their common divisor.
* `Cellstine.isUnit_det_of_plane_basis` — two translations that generate the
  plane sublattice, together with one step between neighbouring planes, form a
  **primitive** cell of the crystal.  This is the exact statement checked
  numerically by `area * d_hkl = V_primitive`.
* `Cellstine.reciprocal_dotProduct_eq_miller` — the reciprocal vector used by
  `_reciprocal_normal` reproduces the Miller level of every lattice point.
* `Cellstine.isLeast_plane_distance`, `Cellstine.isLeast_neighbouring_plane_distance`
  — the distance between the level sets of a reciprocal vector, so neighbouring
  lattice planes are `1 / ‖g‖` apart.
-/

namespace Cellstine

open Matrix

/-! ### Miller levels of an integer lattice -/

/-- The lattice meets the level `1` of the Miller functional exactly when the
indices are coprime.  Non-coprime indices describe the same family of planes
with some of the planes left out, so the engine divides them by their gcd. -/
theorem exists_dotProduct_eq_one_iff_gcd_eq_one (h k l : ℤ) :
    (∃ x : Fin 3 → ℤ, ![h, k, l] ⬝ᵥ x = 1) ↔ Int.gcd (Int.gcd h k) l = 1 := by
  have hdh : ((Int.gcd (Int.gcd h k) l : ℤ)) ∣ h :=
    dvd_trans (Int.gcd_dvd_left _ _) (Int.gcd_dvd_left _ _)
  have hdk : ((Int.gcd (Int.gcd h k) l : ℤ)) ∣ k :=
    dvd_trans (Int.gcd_dvd_left _ _) (Int.gcd_dvd_right _ _)
  have hdl : ((Int.gcd (Int.gcd h k) l : ℤ)) ∣ l := Int.gcd_dvd_right _ _
  constructor
  · rintro ⟨x, hx⟩
    have hexp : h * x 0 + k * x 1 + l * x 2 = 1 := by
      simpa [Fin.sum_univ_three, dotProduct, mul_comm] using hx
    have hd : ((Int.gcd (Int.gcd h k) l : ℤ)) ∣ 1 := by
      rw [← hexp]
      exact dvd_add (dvd_add (hdh.mul_right _) (hdk.mul_right _)) (hdl.mul_right _)
    exact_mod_cast Int.eq_one_of_dvd_one (by positivity) hd
  · intro hg
    obtain ⟨u, v, huv⟩ : ∃ u v : ℤ, Int.gcd h k = h * u + k * v :=
      ⟨Int.gcdA h k, Int.gcdB h k, Int.gcd_eq_gcd_ab h k⟩
    obtain ⟨p, q, hpq⟩ : ∃ p q : ℤ, Int.gcd (Int.gcd h k) l = (Int.gcd h k : ℤ) * p + l * q :=
      ⟨Int.gcdA _ _, Int.gcdB _ _, Int.gcd_eq_gcd_ab _ _⟩
    refine ⟨![u * p, v * p, q], ?_⟩
    have hone : (1 : ℤ) = (Int.gcd (Int.gcd h k) l : ℤ) := by exact_mod_cast hg.symm
    simp only [Fin.sum_univ_three, dotProduct, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.head_cons, Matrix.cons_val_two, Matrix.tail_cons]
    rw [hone, hpq, huv]
    ring

/-! ### The surface cell is primitive -/

/-- **The surface cell of a slab is a primitive cell of the crystal.**

If `v₁` and `v₂` generate the plane sublattice of the Miller functional `hkl`
and `v₃` steps from one lattice plane to the next, then the cell they span has
determinant `±1`: it contains exactly one lattice point, so the slab carries the
bulk density and no repeated content.

The hypotheses `hkl ⬝ᵥ v₁ = 0` and `hkl ⬝ᵥ v₂ = 0`, which the builder also
enforces, are not needed: generating the plane sublattice and stepping between
neighbouring planes already force the cell to be primitive. -/
theorem isUnit_det_of_plane_basis {hkl v₁ v₂ v₃ : Fin 3 → ℤ} (h₃ : hkl ⬝ᵥ v₃ = 1)
    (hspan : ∀ x : Fin 3 → ℤ, hkl ⬝ᵥ x = 0 → ∃ a b : ℤ, x = a • v₁ + b • v₂) :
    IsUnit (Matrix.of ![v₁, v₂, v₃]).det := by
  set M : Matrix (Fin 3) (Fin 3) ℤ := Matrix.of ![v₁, v₂, v₃] with hM
  have hsurj : Function.Surjective M.vecMul := by
    intro x
    set c : ℤ := hkl ⬝ᵥ x with hc
    have hy : hkl ⬝ᵥ (x - c • v₃) = 0 := by
      rw [dotProduct_sub, dotProduct_smul, h₃, ← hc]
      simp
    obtain ⟨a, b, hab⟩ := hspan _ hy
    refine ⟨![a, b, c], ?_⟩
    have hx : x = a • v₁ + b • v₂ + c • v₃ := by
      rw [← hab]; abel
    funext i
    simp [Matrix.vecMul, dotProduct, Fin.sum_univ_three, hM, hx, Pi.add_apply, mul_comm]
  rw [← Matrix.isUnit_iff_isUnit_det]
  exact Matrix.vecMul_surjective_iff_isUnit.mp hsurj

/-! ### The reciprocal vector and the spacing of the planes -/

/-- The reciprocal vector `g = A⁻¹ hkl` of a lattice whose basis vectors are the
rows of `A` reproduces the Miller level of every lattice point: the point with
coordinates `n` has `⟪n A, g⟫ = n ⬝ᵥ hkl`.  This is the vector computed by
`_reciprocal_normal`, before it is scaled to unit length. -/
theorem reciprocal_dotProduct_eq_miller {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ)
    (hA : IsUnit A.det) (hkl coords : Fin n → ℝ) :
    (Aᵀ *ᵥ coords) ⬝ᵥ (A⁻¹ *ᵥ hkl) = coords ⬝ᵥ hkl := by
  rw [dotProduct_mulVec, mulVec_transpose, vecMul_vecMul, Matrix.mul_nonsing_inv _ hA,
    vecMul_one]

/-- **Interplanar spacing.**  Two level sets of a reciprocal vector `g` are
`|c₁ - c₂| / ‖g‖` apart, and that distance is attained. -/
theorem isLeast_plane_distance {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {g : E} (hg : g ≠ 0) (c₁ c₂ : ℝ) :
    IsLeast {d : ℝ | ∃ x y : E, inner ℝ x g = c₁ ∧ inner ℝ y g = c₂ ∧ d = ‖x - y‖}
      (|c₁ - c₂| / ‖g‖) := by
  have hgpos : 0 < ‖g‖ := norm_pos_iff.mpr hg
  constructor
  · refine ⟨(c₁ / ‖g‖ ^ 2) • g, (c₂ / ‖g‖ ^ 2) • g, ?_, ?_, ?_⟩
    · rw [real_inner_smul_left, real_inner_self_eq_norm_sq]
      field_simp
    · rw [real_inner_smul_left, real_inner_self_eq_norm_sq]
      field_simp
    · rw [← sub_smul, norm_smul, ← sub_div, Real.norm_eq_abs, abs_div,
        abs_of_pos (by positivity : (0 : ℝ) < ‖g‖ ^ 2)]
      field_simp
  · rintro d ⟨x, y, hx, hy, rfl⟩
    rw [div_le_iff₀ hgpos]
    calc |c₁ - c₂| = |inner ℝ (x - y) g| := by rw [inner_sub_left, hx, hy]
      _ ≤ ‖x - y‖ * ‖g‖ := abs_real_inner_le_norm _ _

/-- Neighbouring lattice planes of a coprime Miller family are `1 / ‖g‖` apart:
the levels the lattice attains are exactly the integers, so the closest distinct
planes carry consecutive levels. -/
theorem isLeast_neighbouring_plane_distance {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] {g : E} (hg : g ≠ 0) (m : ℤ) :
    IsLeast {d : ℝ | ∃ x y : E, inner ℝ x g = (m + 1 : ℝ) ∧ inner ℝ y g = (m : ℝ) ∧ d = ‖x - y‖}
      (1 / ‖g‖) := by
  simpa using isLeast_plane_distance hg ((m : ℝ) + 1) (m : ℝ)

end Cellstine
