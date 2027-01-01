import Mathlib
import RequestProject.SublatticeIntersection
import RequestProject.LatticeAutomorphisms

/-!
# The conventional cell and the Bravais classification

`core/bravais.py` classifies a lattice from its own symmetry rather than from a
table of cell parameters:

* the point group of the lattice fixes the crystal family;
* the rotation axes of that group fix the directions of the conventional axes,
  and the conventional basis is built from the *shortest* lattice vectors along
  (and perpendicular to) them;
* the centring letter is read off the cosets of the conventional lattice in the
  given one, whose number is the ratio of the two cell volumes.

This file proves what those three steps rest on.

* `Cellstine.pointGroupEquiv`, `Cellstine.card_preservesGram_eq` — a change of
  basis matches the two point groups one for one, and the matching multiplies,
  so the holohedry, its order, and hence the crystal family cannot depend on
  the setting the caller happens to hand in.
* `Cellstine.card_cosets_mul_abs_det` — the multiplicity the code computes as a
  volume ratio really is the number of lattice points per conventional cell.
* `Cellstine.det_smul_conventionalCoords`, `Cellstine.twelve_mul_coords_isInt` —
  the fractional coordinates of a lattice point in the conventional basis are
  rationals whose denominator divides the index, so for an index of at most
  four (`P`, `I`, base centring, `R`, `F`) they are exact twelfths.  That is
  what makes the integer key `round(12 x)` in `_centring_from_cosets` lossless,
  and what makes its consistency check a genuine test of the classification.
* `Cellstine.exists_primitive_axis_generator` — the shortest lattice vector
  along a symmetry axis divides every lattice vector along that axis, so
  `_shortest_along` returns a generator of the whole axial sublattice: no
  smaller conventional cell along that axis exists.

## Main results

* `Cellstine.card_preservesGram_eq`
* `Cellstine.card_cosets_mul_abs_det`
* `Cellstine.twelve_mul_coords_isInt`
* `Cellstine.exists_primitive_axis_generator`
-/

namespace Cellstine

open Matrix

variable {n : ℕ}

/-! ### The classification does not depend on the basis -/

/-- **The point groups of two bases of the same lattice match one for one.**
If `T` is unimodular with inverse `S`, then `W ↦ Tᵀ W Sᵀ` is a bijection from
the automorphisms of the metric `T G Tᵀ` onto those of `G`. -/
def pointGroupEquiv {G T S : Matrix (Fin n) (Fin n) ℝ} (hTS : T * S = 1) (hST : S * T = 1) :
    {W : Matrix (Fin n) (Fin n) ℝ // PreservesGram (T * G * Tᵀ) W} ≃
      {W : Matrix (Fin n) (Fin n) ℝ // PreservesGram G W} where
  toFun W := ⟨Tᵀ * (W : Matrix _ _ ℝ) * Sᵀ, (preservesGram_conj hTS hST).mp W.2⟩
  invFun V := ⟨Sᵀ * (V : Matrix _ _ ℝ) * Tᵀ, by
    have hG : S * (T * G * Tᵀ) * Sᵀ = G := by
      rw [show S * (T * G * Tᵀ) = (S * T) * G * Tᵀ by simp [Matrix.mul_assoc], hST,
        Matrix.one_mul, Matrix.mul_assoc,
        show Tᵀ * Sᵀ = 1 by rw [← Matrix.transpose_mul, hST, Matrix.transpose_one],
        Matrix.mul_one]
    exact preservesGram_conj_of (G := T * G * Tᵀ) (T := S) (S := T) hTS (by rw [hG]; exact V.2)⟩
  left_inv W := by
    have hSt : Sᵀ * Tᵀ = 1 := by rw [← Matrix.transpose_mul, hTS, Matrix.transpose_one]
    refine Subtype.ext ?_
    show Sᵀ * (Tᵀ * (W : Matrix _ _ ℝ) * Sᵀ) * Tᵀ = (W : Matrix _ _ ℝ)
    rw [show Sᵀ * (Tᵀ * (W : Matrix _ _ ℝ) * Sᵀ) = (Sᵀ * Tᵀ) * (W : Matrix _ _ ℝ) * Sᵀ by
        simp [Matrix.mul_assoc], hSt, Matrix.one_mul, Matrix.mul_assoc, hSt, Matrix.mul_one]
  right_inv V := by
    have hTt : Tᵀ * Sᵀ = 1 := by rw [← Matrix.transpose_mul, hST, Matrix.transpose_one]
    refine Subtype.ext ?_
    show Tᵀ * (Sᵀ * (V : Matrix _ _ ℝ) * Tᵀ) * Sᵀ = (V : Matrix _ _ ℝ)
    rw [show Tᵀ * (Sᵀ * (V : Matrix _ _ ℝ) * Tᵀ) = (Tᵀ * Sᵀ) * (V : Matrix _ _ ℝ) * Tᵀ by
        simp [Matrix.mul_assoc], hTt, Matrix.one_mul, Matrix.mul_assoc, hTt, Matrix.mul_one]

@[simp] theorem pointGroupEquiv_apply {G T S : Matrix (Fin n) (Fin n) ℝ} (hTS : T * S = 1)
    (hST : S * T = 1) (W : {W : Matrix (Fin n) (Fin n) ℝ // PreservesGram (T * G * Tᵀ) W}) :
    ((pointGroupEquiv hTS hST) W : Matrix (Fin n) (Fin n) ℝ) = Tᵀ * (W : Matrix _ _ ℝ) * Sᵀ :=
  rfl

/-- The matching is multiplicative, so it is an isomorphism of groups and not
merely a bijection: the two point groups have the same structure. -/
theorem pointGroupEquiv_mul {G T S : Matrix (Fin n) (Fin n) ℝ} (hTS : T * S = 1) (hST : S * T = 1)
    (W V : {W : Matrix (Fin n) (Fin n) ℝ // PreservesGram (T * G * Tᵀ) W}) :
    (Tᵀ * (W : Matrix _ _ ℝ) * Sᵀ) * (Tᵀ * (V : Matrix _ _ ℝ) * Sᵀ)
      = Tᵀ * ((W : Matrix _ _ ℝ) * (V : Matrix _ _ ℝ)) * Sᵀ := by
  have hTt : Tᵀ * Sᵀ = 1 := by rw [← Matrix.transpose_mul, hST, Matrix.transpose_one]
  calc (Tᵀ * (W : Matrix _ _ ℝ) * Sᵀ) * (Tᵀ * (V : Matrix _ _ ℝ) * Sᵀ)
      = Tᵀ * (W : Matrix _ _ ℝ) * (Sᵀ * Tᵀ) * ((V : Matrix _ _ ℝ) * Sᵀ) := by
        simp [Matrix.mul_assoc]
    _ = Tᵀ * ((W : Matrix _ _ ℝ) * (V : Matrix _ _ ℝ)) * Sᵀ := by
        rw [show Sᵀ * Tᵀ = 1 by rw [← Matrix.transpose_mul, hTS, Matrix.transpose_one]]
        simp [Matrix.mul_assoc]

/-- **The order of the holohedry is a property of the lattice.**  Reducing or
re-indexing the basis changes no answer, so the crystal family the code reads
off the point group is well defined. -/
theorem card_preservesGram_eq {G T S : Matrix (Fin n) (Fin n) ℝ} (hTS : T * S = 1)
    (hST : S * T = 1) :
    Nat.card {W : Matrix (Fin n) (Fin n) ℝ // PreservesGram (T * G * Tᵀ) W}
      = Nat.card {W : Matrix (Fin n) (Fin n) ℝ // PreservesGram G W} :=
  Nat.card_congr (pointGroupEquiv hTS hST)

/-! ### The index of the conventional cell -/

/-- The conventional cell `C = M L` has volume `|det M|` times the primitive
one, which is the ratio `_centring_from_cosets` rounds to an integer. -/
theorem abs_det_conventional (L : Matrix (Fin n) (Fin n) ℝ) (M : Matrix (Fin n) (Fin n) ℤ) :
    |((M.map (Int.cast : ℤ → ℝ)) * L).det| = (M.det.natAbs : ℝ) * |L.det| := by
  have h : (M.map (Int.cast : ℤ → ℝ)).det = ((M.det : ℤ) : ℝ) := by
    simpa using (RingHom.map_det (Int.castRingHom ℝ) M).symm
  rw [Matrix.det_mul, abs_mul, h, Nat.cast_natAbs, Int.cast_abs]

/-- **The multiplicity is the number of lattice points per conventional cell.**
The volume ratio the code computes equals the number of cosets of the
conventional lattice in the given one, which is the number of centring vectors
it then lists. -/
theorem card_cosets_mul_abs_det {M : Matrix (Fin n) (Fin n) ℤ} (hM : M.det ≠ 0)
    (L : Matrix (Fin n) (Fin n) ℝ) :
    (Nat.card ((Fin n → ℤ) ⧸ rowLattice M) : ℝ) * |L.det|
      = |((M.map (Int.cast : ℤ → ℝ)) * L).det| := by
  rw [card_quotient_rowLattice hM, abs_det_conventional]

/-! ### The centring vectors are exact twelfths -/

/-- The fractional coordinates `x` of a lattice point `v` in the conventional
basis have denominator dividing the index: `det M • x` is an integer vector. -/
theorem det_smul_conventionalCoords {M : Matrix (Fin n) (Fin n) ℤ} {v : Fin n → ℤ}
    {x : Fin n → ℚ} (hx : x ᵥ* M.map (Int.cast : ℤ → ℚ) = fun j => (v j : ℚ)) (j : Fin n) :
    (M.det : ℚ) * x j = ((v ᵥ* M.adjugate) j : ℤ) := by
  have hmap : (M * M.adjugate).map (Int.cast : ℤ → ℚ)
      = (M.map (Int.cast : ℤ → ℚ)) * ((M.adjugate).map (Int.cast : ℤ → ℚ)) :=
    Matrix.map_mul (f := Int.castRingHom ℚ)
  have key := congrArg (fun y : Fin n → ℚ => y ᵥ* ((M.adjugate).map (Int.cast : ℤ → ℚ))) hx
  simp only [vecMul_vecMul, ← hmap, Matrix.mul_adjugate] at key
  have hsm : ((M.det • (1 : Matrix (Fin n) (Fin n) ℤ)).map (Int.cast : ℤ → ℚ))
      = (M.det : ℚ) • (1 : Matrix (Fin n) (Fin n) ℚ) := by
    ext a b
    simp only [Matrix.map_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul,
      mul_ite, mul_one, mul_zero, apply_ite (Int.cast : ℤ → ℚ), Int.cast_zero]
  rw [hsm] at key
  have hj := congrFun key j
  simp only [vecMul, dotProduct, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul, mul_ite,
    mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, if_true, Matrix.map_apply] at hj
  rw [show (((v ᵥ* M.adjugate) j : ℤ) : ℚ) = ∑ i, ((v i : ℚ)) * ((M.adjugate i j : ℤ) : ℚ) from by
    simp [vecMul, dotProduct]]
  rw [← hj]
  ring

/-- Every conventional-cell index that can occur — `1` for `P`, `2` for `I` and
the base centrings, `3` for `R`, `4` for `F` — divides twelve. -/
theorem det_dvd_twelve {M : Matrix (Fin n) (Fin n) ℤ} (h0 : M.det ≠ 0)
    (h4 : M.det.natAbs ≤ 4) : M.det ∣ 12 := by
  have hnat : M.det.natAbs ∣ 12 := by
    have h1 : M.det.natAbs ≠ 0 := by simpa using h0
    interval_cases h : M.det.natAbs <;> simp_all
  exact Int.natAbs_dvd.mp (by exact_mod_cast hnat)

/-- **The integer key is lossless.**  For an index of at most four the
conventional coordinates of every lattice point are exact twelfths, so the key
`round(12 x)` used to collect the cosets loses nothing, and the equality check
that follows it fails exactly when the cell is not a sublattice of small
index. -/
theorem twelve_mul_coords_isInt {M : Matrix (Fin n) (Fin n) ℤ} (h0 : M.det ≠ 0)
    (h4 : M.det.natAbs ≤ 4) {v : Fin n → ℤ} {x : Fin n → ℚ}
    (hx : x ᵥ* M.map (Int.cast : ℤ → ℚ) = fun j => (v j : ℚ)) (j : Fin n) :
    ∃ k : ℤ, (12 : ℚ) * x j = (k : ℚ) := by
  obtain ⟨c, hc⟩ := det_dvd_twelve h0 h4
  refine ⟨c * (v ᵥ* M.adjugate) j, ?_⟩
  have hx' := det_smul_conventionalCoords hx j
  have : (12 : ℚ) = (M.det : ℚ) * (c : ℚ) := by exact_mod_cast congrArg (Int.cast : ℤ → ℚ) hc
  rw [this, mul_comm ((M.det : ℚ)) ((c : ℚ)), mul_assoc, hx']
  push_cast
  ring

/-! ### The shortest vector along an axis generates the axis -/

/-- If a rational multiple of an integer is again an integer, the denominator
divides that integer. -/
theorem den_dvd_of_mul_int (r : ℚ) (m k : ℤ) (h : r * (m : ℚ) = (k : ℚ)) : (r.den : ℤ) ∣ m := by
  have hnum : (r.num : ℚ) = r * (r.den : ℚ) := by rw [Rat.mul_den_eq_num]
  have hq : (r.num * m : ℚ) = (k * r.den : ℚ) := by
    rw [hnum, mul_comm (r * (r.den : ℚ)) (m : ℚ), ← mul_assoc, mul_comm (m : ℚ) r, h]
  have hz : r.num * m = k * (r.den : ℤ) := by exact_mod_cast hq
  have hdvd : (r.den : ℤ) ∣ r.num * m := ⟨k, by linarith [hz]⟩
  have hcop : IsCoprime (r.den : ℤ) r.num := by
    rw [Int.isCoprime_iff_gcd_eq_one]
    simpa [Int.gcd, Nat.Coprime, Nat.coprime_comm] using r.reduced
  exact hcop.dvd_of_dvd_mul_left hdvd

/-- **`_shortest_along` returns a generator.**  Every nonzero lattice vector is
an integer multiple of a primitive one, and every lattice vector parallel to it
is an integer multiple of that same primitive vector.  So the shortest lattice
vector along a symmetry axis divides all the others: the conventional cell
built from it is as small as an axis-aligned cell can be. -/
theorem exists_primitive_axis_generator {v : Fin n → ℤ} (hv : v ≠ 0) :
    ∃ w : Fin n → ℤ, (∃ g : ℤ, 0 < g ∧ v = g • w) ∧
      ∀ u : Fin n → ℤ, ∀ q : ℚ, (fun i => (u i : ℚ)) = q • (fun i => (v i : ℚ)) →
        ∃ k : ℤ, u = k • w := by
  obtain ⟨i₀, hi₀⟩ : ∃ i, v i ≠ 0 := by
    by_contra h
    push_neg at h
    exact hv (funext h)
  have hne : (Finset.univ : Finset (Fin n)).Nonempty := ⟨i₀, Finset.mem_univ _⟩
  obtain ⟨w, hw, hgcd⟩ := Finset.extract_gcd (s := (Finset.univ : Finset (Fin n))) v hne
  set d : ℤ := (Finset.univ : Finset (Fin n)).gcd v with hd
  have hdne : d ≠ 0 := by
    intro h
    exact hi₀ (by simpa [h] using hw i₀ (Finset.mem_univ _))
  have hdpos : 0 < d := by
    have habs : |d| = d := by rw [hd, Int.abs_eq_normalize, Finset.normalize_gcd]
    have := abs_nonneg d
    omega
  refine ⟨w, ⟨d, hdpos, funext fun i => ?_⟩, ?_⟩
  · simpa [smul_eq_mul] using hw i (Finset.mem_univ _)
  · intro u q hu
    set r : ℚ := q * (d : ℚ) with hr
    have hui : ∀ i, (u i : ℚ) = r * (w i : ℚ) := by
      intro i
      have hi := congrFun hu i
      simp only [Pi.smul_apply, smul_eq_mul] at hi
      rw [hi, hr, hw i (Finset.mem_univ _)]
      push_cast
      ring
    have hden : ∀ i, ((r.den : ℤ)) ∣ w i := by
      intro i
      by_cases hwi : w i = 0
      · simp [hwi]
      · exact den_dvd_of_mul_int r (w i) (u i) (hui i).symm
    have hd1 : ((r.den : ℤ)) ∣ 1 := by
      rw [← hgcd]
      exact Finset.dvd_gcd fun b _ => hden b
    have hden1 : r.den = 1 := by
      have h1 := Int.le_of_dvd one_pos hd1
      have h2 : 0 < (r.den : ℤ) := by exact_mod_cast r.pos
      omega
    refine ⟨r.num, funext fun i => ?_⟩
    have hrint : (r.num : ℚ) = r := (Rat.den_eq_one_iff r).mp hden1
    have hi := hui i
    rw [← hrint] at hi
    exact_mod_cast hi

end Cellstine
