import Mathlib
import RequestProject.CoincidenceIndex

/-!
# The arithmetic of a commensurate twisted bilayer

A twisted bilayer of a triangular material is commensurate exactly at the angles
indexed by a pair of integers `(m, n)`.  This file proves the four numbers that
`moire find`, `moire make` and `defect analyse` report for such a cell, in the
form in which they are quoted for twisted bilayer MoS2:

* the **twist angle** satisfies `cos θ = (m² + 4mn + n²) / (2 N)` with
  `N = m² + mn + n²`;
* the moiré cell contains **`N` primitive cells per layer**, hence `N` atoms of
  each atomic plane of the layer -- for MoS2, `6N` atoms in the bilayer, `4N` of
  them sulfur, `N` in each of the four sulfur planes;
* the three-fold rotation that survives the twist acts on those `N` sites with
  exactly **`(N + 2) / 3` orbits** whenever `3 ∤ N`, which is the number of
  inequivalent single-atom defect sites in one atomic plane.

## Main results

* `Cellstine.cos_twistAngle` — the commensurate twist angle of the index pair.
* `Cellstine.det_twistMatrix`, `Cellstine.card_moire_cell` — the moiré cell holds
  `N` primitive cells.
* `Cellstine.rotationRoot_sq_add_self_add_one` — the three-fold rotation acts on
  the cell as multiplication by `m / n`, a primitive cube root of unity.
* `Cellstine.card_rotationOrbits_mul_three` and
  `Cellstine.card_rotationOrbits` — the orbit count `(N + 2) / 3`.
* `Cellstine.mos2_reference_table` — the six published AA'-MoS2 rows.
-/

namespace Cellstine

open Finset

/-! ## The commensuration index and its supercell -/

/-- The commensuration index `N = m² + mn + n²` of a triangular lattice: the
number of primitive cells inside the moiré cell of the twist indexed by
`(m, n)`. -/
def moireIndex (m n : ℤ) : ℤ := m ^ 2 + m * n + n ^ 2

/-- The supercell matrix of the twist indexed by `(m, n)`: its columns are the
moiré vector `m a₁ + n a₂` and that vector turned by 60°. -/
def twistMatrix (m n : ℤ) : Matrix (Fin 2) (Fin 2) ℤ := !![m, -n; n, m + n]

@[simp] theorem det_twistMatrix (m n : ℤ) : (twistMatrix m n).det = moireIndex m n := by
  simp [twistMatrix, moireIndex, Matrix.det_fin_two_of]
  ring

theorem moireIndex_pos {m n : ℤ} (h : m ≠ 0 ∨ n ≠ 0) : 0 < moireIndex m n := by
  have key : 4 * moireIndex m n = (2 * m + n) ^ 2 + 3 * n ^ 2 := by
    simp [moireIndex]; ring
  rcases h with hm | hn
  · rcases eq_or_ne n 0 with rfl | hn
    · have : 0 < m ^ 2 := lt_of_le_of_ne (sq_nonneg m) (Ne.symm (pow_ne_zero 2 hm))
      simpa [moireIndex] using this
    · have hn2 : 0 < n ^ 2 := lt_of_le_of_ne (sq_nonneg n) (Ne.symm (pow_ne_zero 2 hn))
      nlinarith [sq_nonneg (2 * m + n)]
  · have hn2 : 0 < n ^ 2 := lt_of_le_of_ne (sq_nonneg n) (Ne.symm (pow_ne_zero 2 hn))
    nlinarith [sq_nonneg (2 * m + n)]

/-- **The moiré cell holds `N` primitive cells.**  Every atom count the search
reports is this index times the number of atoms in the primitive cell. -/
theorem card_moire_cell {m n : ℤ} (h : m ≠ 0 ∨ n ≠ 0) :
    Nat.card ((Fin 2 → ℤ) ⧸ (LinearMap.range (Matrix.toLin' (twistMatrix m n))))
      = (moireIndex m n).natAbs := by
  have hdet : (twistMatrix m n).det ≠ 0 := by
    rw [det_twistMatrix]
    exact (moireIndex_pos h).ne'
  simpa [det_twistMatrix] using card_quotient_range_eq_natAbs_det hdet

/-! ## The twist angle -/

/-- The lattice vector `m a₁ + n a₂` of a triangular lattice of constant `a`,
with `a₁` along `x` and `a₂` at 60° to it. -/
noncomputable def hexVector (a : ℝ) (m n : ℤ) : EuclideanSpace ℝ (Fin 2) :=
  !₂[a * ((m : ℝ) + (n : ℝ) / 2), a * (n : ℝ) * Real.sqrt 3 / 2]

theorem norm_hexVector_sq (a : ℝ) (m n : ℤ) :
    ‖hexVector a m n‖ ^ 2 = a ^ 2 * ((m : ℝ) ^ 2 + m * n + n ^ 2) := by
  have h3 : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  simp only [EuclideanSpace.norm_eq, hexVector, Fin.sum_univ_two]
  rw [Real.sq_sqrt (by positivity)]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Real.norm_eq_abs, sq_abs]
  linear_combination (a ^ 2 * (n : ℝ) ^ 2 / 4) * h3

theorem inner_hexVector (a : ℝ) (m n : ℤ) :
    (inner ℝ (hexVector a m n) (hexVector a n m) : ℝ)
      = a ^ 2 * ((m : ℝ) ^ 2 + 4 * m * n + n ^ 2) / 2 := by
  have h3 : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  simp only [hexVector, EuclideanSpace.inner_eq_star_dotProduct, dotProduct, Fin.sum_univ_two]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, star_trivial]
  linear_combination (a ^ 2 * (n : ℝ) * m / 4) * h3

theorem norm_hexVector_swap (a : ℝ) (m n : ℤ) :
    ‖hexVector a n m‖ = ‖hexVector a m n‖ := by
  have h : ‖hexVector a n m‖ ^ 2 = ‖hexVector a m n‖ ^ 2 := by
    rw [norm_hexVector_sq, norm_hexVector_sq]; ring
  nlinarith [norm_nonneg (hexVector a n m), norm_nonneg (hexVector a m n), h,
    sq_nonneg (‖hexVector a n m‖ - ‖hexVector a m n‖)]

/-- **The commensurate twist angle.**  The two layers of the commensurate cell
indexed by `(m, n)` carry the same moiré vector, one as `m a₁ + n a₂` and the
other as `n a₁ + m a₂`; the angle between them is the twist, and its cosine is
`(m² + 4mn + n²) / (2 N)`. -/
theorem cos_twistAngle {a : ℝ} (ha : a ≠ 0) {m n : ℤ} (h : m ≠ 0 ∨ n ≠ 0) :
    Real.cos (InnerProductGeometry.angle (hexVector a m n) (hexVector a n m))
      = ((m : ℝ) ^ 2 + 4 * m * n + n ^ 2) / (2 * ((m : ℝ) ^ 2 + m * n + n ^ 2)) := by
  have hpos : (0 : ℝ) < (m : ℝ) ^ 2 + m * n + n ^ 2 := by
    have := moireIndex_pos h
    have : (0 : ℤ) < m ^ 2 + m * n + n ^ 2 := by simpa [moireIndex] using this
    exact_mod_cast this
  have hnormsq : ‖hexVector a m n‖ ^ 2 = a ^ 2 * ((m : ℝ) ^ 2 + m * n + n ^ 2) :=
    norm_hexVector_sq a m n
  have hprod : ‖hexVector a m n‖ * ‖hexVector a n m‖ = a ^ 2 * ((m : ℝ) ^ 2 + m * n + n ^ 2) := by
    rw [norm_hexVector_swap a m n, ← sq, hnormsq]
  rw [InnerProductGeometry.cos_angle, inner_hexVector, hprod]
  have hne : a ^ 2 * ((m : ℝ) ^ 2 + m * n + n ^ 2) ≠ 0 := by positivity
  field_simp

/-! ## The three-fold rotation on the sites of the moiré cell

Number the `N` sites of one atomic plane inside the moiré cell by `ZMod N`.  The
three-fold rotation that survives the twist acts on them as multiplication by a
primitive cube root of unity `ζ`, and the inequivalent defect sites of that plane
are its orbits. -/

section Rotation

variable {N : ℕ} {ζ : ZMod N}

theorem rotationRoot_isUnit (hζ : ζ ^ 2 + ζ + 1 = 0) : IsUnit ζ :=
  IsUnit.of_mul_eq_one (-(ζ + 1)) (by linear_combination -hζ)

theorem rotationRoot_pow_three (hζ : ζ ^ 2 + ζ + 1 = 0) : ζ ^ 3 = 1 := by
  linear_combination (ζ - 1) * hζ

theorem rotationRoot_sq (hζ : ζ ^ 2 + ζ + 1 = 0) : (ζ ^ 2) ^ 2 + ζ ^ 2 + 1 = 0 := by
  have h3 : ζ ^ 3 = 1 := rotationRoot_pow_three hζ
  linear_combination ζ * h3 + hζ

/-- Away from the characteristic-three case the rotation has a single fixed
site, the centre of the cell. -/
theorem eq_zero_of_rotation_fixed (h3 : ¬ (3 ∣ N)) (hζ : ζ ^ 2 + ζ + 1 = 0) {x : ZMod N}
    (hx : ζ * x = x) : x = 0 := by
  have hunit : IsUnit (3 : ZMod N) := by
    have h : ((3 : ℕ) : ZMod N) = (3 : ZMod N) := by push_cast; ring
    rw [← h, ZMod.isUnit_iff_coprime]
    exact (Nat.Prime.coprime_iff_not_dvd (by norm_num)).mpr h3
  have hzu : IsUnit ζ := rotationRoot_isUnit hζ
  have h1 : (ζ - 1) * x = 0 := by linear_combination hx
  have h2 : (ζ - 1) * ((ζ - 1) * x) = 0 := by rw [h1, mul_zero]
  have key : ((3 : ZMod N) * ζ) * x = 0 := by linear_combination -h2 + x * hζ
  exact ((hunit.mul hzu).mul_right_eq_zero).mp key

variable [NeZero N]

/-- The orbit of one site under the three-fold rotation. -/
def rotationOrbit (ζ x : ZMod N) : Finset (ZMod N) := {x, ζ * x, ζ ^ 2 * x}

/-- The inequivalent sites of one atomic plane: the distinct rotation orbits. -/
def rotationOrbits (N : ℕ) [NeZero N] (ζ : ZMod N) : Finset (Finset (ZMod N)) :=
  Finset.image (rotationOrbit ζ) Finset.univ

omit [NeZero N] in
theorem self_mem_rotationOrbit (x : ZMod N) : x ∈ rotationOrbit ζ x := by
  simp [rotationOrbit]

omit [NeZero N] in
theorem rotationOrbit_rotate (hζ : ζ ^ 2 + ζ + 1 = 0) (x : ZMod N) :
    rotationOrbit ζ (ζ * x) = rotationOrbit ζ x := by
  have h3 := rotationRoot_pow_three hζ
  have h1 : ζ ^ 2 * (ζ * x) = x := by
    calc ζ ^ 2 * (ζ * x) = ζ ^ 3 * x := by ring
      _ = x := by rw [h3, one_mul]
  have h2 : ζ * (ζ * x) = ζ ^ 2 * x := by ring
  show ({ζ * x, ζ * (ζ * x), ζ ^ 2 * (ζ * x)} : Finset (ZMod N)) = {x, ζ * x, ζ ^ 2 * x}
  rw [h1, h2]
  ext y
  simp only [mem_insert, mem_singleton]
  tauto

omit [NeZero N] in
theorem rotationOrbit_eq_of_mem (hζ : ζ ^ 2 + ζ + 1 = 0) {x y : ZMod N}
    (hx : x ∈ rotationOrbit ζ y) : rotationOrbit ζ x = rotationOrbit ζ y := by
  simp only [rotationOrbit, mem_insert, mem_singleton] at hx
  rcases hx with rfl | rfl | rfl
  · rfl
  · exact rotationOrbit_rotate hζ y
  · have h : ζ ^ 2 * y = ζ * (ζ * y) := by ring
    rw [h, rotationOrbit_rotate hζ, rotationOrbit_rotate hζ]

/-- The sites that share an orbit with `y` are exactly the orbit of `y`. -/
theorem filter_rotationOrbit_eq (hζ : ζ ^ 2 + ζ + 1 = 0) (y : ZMod N) :
    (Finset.univ.filter fun x => rotationOrbit ζ x = rotationOrbit ζ y) = rotationOrbit ζ y := by
  ext x
  simp only [mem_filter, mem_univ, true_and]
  constructor
  · intro h
    rw [← h]
    exact self_mem_rotationOrbit x
  · intro h
    exact rotationOrbit_eq_of_mem hζ h

omit [NeZero N] in
theorem rotationOrbit_zero : rotationOrbit ζ (0 : ZMod N) = {0} := by
  simp [rotationOrbit]

omit [NeZero N] in
/-- Every site but the centre lies in a free orbit of three. -/
theorem card_rotationOrbit (h3 : ¬ (3 ∣ N)) (hζ : ζ ^ 2 + ζ + 1 = 0) {y : ZMod N} (hy : y ≠ 0) :
    (rotationOrbit ζ y).card = 3 := by
  have hzu : IsUnit ζ := rotationRoot_isUnit hζ
  have hfix : ζ * y ≠ y := fun h => hy (eq_zero_of_rotation_fixed h3 hζ h)
  have hfix2 : ζ ^ 2 * y ≠ y := fun h =>
    hy (eq_zero_of_rotation_fixed h3 (rotationRoot_sq hζ) (by simpa using h))
  have hne : ζ ^ 2 * y ≠ ζ * y := by
    intro h
    refine hfix ?_
    have : ζ * (ζ * y - y) = 0 := by linear_combination h
    have := (hzu.mul_right_eq_zero).mp this
    linear_combination this
  rw [rotationOrbit]
  rw [card_insert_of_notMem (by simp [Ne.symm hfix, Ne.symm hfix2]),
    card_insert_of_notMem (by simp [Ne.symm hne]), card_singleton]

/-- **The inequivalent sites of one atomic plane.**  With `3 ∤ N` the three-fold
rotation fixes only the centre of the moiré cell, so the `N` sites of a plane
fall into `(N + 2) / 3` orbits: one fixed site and `(N - 1) / 3` free triples. -/
theorem card_rotationOrbits_mul_three (h3 : ¬ (3 ∣ N)) (hζ : ζ ^ 2 + ζ + 1 = 0) :
    (rotationOrbits N ζ).card * 3 = N + 2 := by
  classical
  have hcover : ∀ x ∈ (Finset.univ : Finset (ZMod N)), rotationOrbit ζ x ∈ rotationOrbits N ζ := by
    intro x _
    exact mem_image_of_mem _ (mem_univ x)
  have hsum := Finset.card_eq_sum_card_fiberwise hcover
  have hcard : (Finset.univ : Finset (ZMod N)).card = N := by
    simp [ZMod.card]
  have hfiber : ∀ s ∈ rotationOrbits N ζ,
      (Finset.univ.filter fun x => rotationOrbit ζ x = s).card = s.card := by
    intro s hs
    obtain ⟨y, -, rfl⟩ := Finset.mem_image.mp hs
    rw [filter_rotationOrbit_eq hζ]
  rw [hcard] at hsum
  have hzero : ({0} : Finset (ZMod N)) ∈ rotationOrbits N ζ := by
    have : rotationOrbit ζ (0 : ZMod N) ∈ rotationOrbits N ζ :=
      mem_image_of_mem _ (mem_univ _)
    rwa [rotationOrbit_zero] at this
  have hsum' : N = ∑ s ∈ rotationOrbits N ζ, s.card :=
    hsum.trans (Finset.sum_congr rfl hfiber)
  have hsplit : ∑ s ∈ rotationOrbits N ζ, s.card
      = ({0} : Finset (ZMod N)).card
        + ∑ s ∈ (rotationOrbits N ζ).erase {0}, s.card := by
    rw [← Finset.sum_erase_add _ _ hzero]
    ring
  have hthree : ∀ s ∈ (rotationOrbits N ζ).erase ({0} : Finset (ZMod N)), s.card = 3 := by
    intro s hs
    have hs0 : s ≠ ({0} : Finset (ZMod N)) := (Finset.mem_erase.mp hs).1
    obtain ⟨y, -, rfl⟩ := Finset.mem_image.mp (Finset.mem_erase.mp hs).2
    have hy : y ≠ 0 := by
      rintro rfl
      exact hs0 rotationOrbit_zero
    exact card_rotationOrbit h3 hζ hy
  have herase : ∑ s ∈ (rotationOrbits N ζ).erase ({0} : Finset (ZMod N)), s.card
      = ((rotationOrbits N ζ).erase ({0} : Finset (ZMod N))).card * 3 := by
    rw [Finset.sum_congr rfl hthree, Finset.sum_const, smul_eq_mul]
  have hcarderase : ((rotationOrbits N ζ).erase ({0} : Finset (ZMod N))).card
      = (rotationOrbits N ζ).card - 1 := Finset.card_erase_of_mem hzero
  have hone : 1 ≤ (rotationOrbits N ζ).card := Finset.card_pos.mpr ⟨_, hzero⟩
  rw [hsplit, herase, hcarderase, card_singleton] at hsum'
  omega

/-- The same count, written the way it is quoted. -/
theorem card_rotationOrbits (h3 : ¬ (3 ∣ N)) (hζ : ζ ^ 2 + ζ + 1 = 0) :
    (rotationOrbits N ζ).card = (N + 2) / 3 := by
  have := card_rotationOrbits_mul_three h3 hζ
  omega

end Rotation

/-! ## The rotation really does act on the cell

The sites of one atomic plane inside the moiré cell are the classes of the layer
lattice `ℤ²` modulo the moiré sublattice.  Labelling `x a₁ + y a₂` by `x + y t`
for a suitable `t : ZMod N` identifies them with `ZMod N`, and turns the 120°
rotation of the lattice into multiplication by `t - 1`.  So the orbit count
proved above really is the number of inequivalent sites of the plane. -/


/-! ## The cube root that labels the sites -/

/-- **The rotation is a primitive cube root of unity.**  For coprime `(m, n)`
the class of `m / n` in `ZMod N` squares and sums to zero, so it is the action
of the three-fold rotation on the sites of the moiré cell. -/
theorem rotationRoot_sq_add_self_add_one {m n N : ℕ} (hmn : Nat.Coprime m n)
    (hN : N = m ^ 2 + m * n + n ^ 2) :
    ((m : ZMod N) * (n : ZMod N)⁻¹) ^ 2 + (m : ZMod N) * (n : ZMod N)⁻¹ + 1 = 0 := by
  subst hN
  set N := m ^ 2 + m * n + n ^ 2 with hNdef
  have hcop : Nat.Coprime n N := by
    have hsq : Nat.Coprime n (m ^ 2) := (hmn.symm.pow_right 2)
    have hrw : N = m ^ 2 + n * (m + n) := by rw [hNdef]; ring
    rw [hrw]
    exact (Nat.coprime_add_mul_left_right n (m ^ 2) (m + n)).mpr hsq
  have hu : (n : ZMod N) * ((n : ZMod N))⁻¹ = 1 := ZMod.coe_mul_inv_eq_one n hcop
  have hzero : ((m : ZMod N)) ^ 2 + (m : ZMod N) * (n : ZMod N) + (n : ZMod N) ^ 2 = 0 := by
    have : ((N : ℕ) : ZMod N) = 0 := ZMod.natCast_self N
    have hN : ((m ^ 2 + m * n + n ^ 2 : ℕ) : ZMod N) = 0 := this
    push_cast at hN
    linear_combination hN
  linear_combination ((n : ZMod N)⁻¹) ^ 2 * hzero
    - ((m : ZMod N) * (n : ZMod N)⁻¹ + (n : ZMod N) * (n : ZMod N)⁻¹ + 1) * hu

section Sites

open Matrix

variable {N : ℕ}

/-- The 120° rotation of a triangular lattice, in the basis `(a₁, a₂)`. -/
def rotationMatrix : Matrix (Fin 2) (Fin 2) ℤ := !![-1, -1; 1, 0]

@[simp] theorem rotationMatrix_pow_three : rotationMatrix ^ 3 = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [rotationMatrix, pow_succ, Matrix.mul_apply, Fin.sum_univ_two]

/-- Label the site `x a₁ + y a₂` of the layer lattice by `x + y t`. -/
def siteHom (t : ZMod N) : (Fin 2 → ℤ) →ₗ[ℤ] ZMod N where
  toFun v := (v 0 : ZMod N) + (v 1 : ZMod N) * t
  map_add' := by intro u v; simp; ring
  map_smul' := by intro c v; simp [zsmul_eq_mul]; ring

/-- **The rotation becomes multiplication.**  On the labels, the 120° rotation of
the lattice is multiplication by the primitive cube root `t - 1`. -/
theorem siteHom_rotate (t : ZMod N) (ht : t ^ 2 = t - 1) (v : Fin 2 → ℤ) :
    siteHom t (rotationMatrix.mulVec v) = (t - 1) * siteHom t v := by
  simp [siteHom, rotationMatrix, dotProduct, Fin.sum_univ_two]
  linear_combination (-(v 1 : ZMod N)) * ht

theorem rotationRoot_of_siteLabel {t : ZMod N} (ht : t ^ 2 = t - 1) :
    (t - 1) ^ 2 + (t - 1) + 1 = 0 := by linear_combination ht

theorem siteHom_surjective [NeZero N] (t : ZMod N) : Function.Surjective (siteHom t) := by
  intro x
  exact ⟨![x.val, 0], by simp [siteHom]⟩

/-- The moiré sublattice is invisible to the labelling: two sites of the layer
that differ by a moiré vector carry the same label. -/
theorem siteHom_twistMatrix {m n : ℕ} (t : ZMod N) (ht : t ^ 2 = t - 1)
    (hmt : (m : ZMod N) + n * t = 0) (w : Fin 2 → ℤ) :
    siteHom t ((twistMatrix (m : ℤ) (n : ℤ)).mulVec w) = 0 := by
  have key : ((m : ZMod N) + n) * t = n := by
    linear_combination t * hmt + (-(n : ZMod N)) * ht
  simp [siteHom, twistMatrix, dotProduct, Fin.sum_univ_two]
  linear_combination ((w 0 : ZMod N)) * hmt + ((w 1 : ZMod N)) * key

theorem range_twistMatrix_le_ker_siteHom {m n : ℕ} {t : ZMod N} (ht : t ^ 2 = t - 1)
    (hmt : (m : ZMod N) + n * t = 0) :
    LinearMap.range (Matrix.toLin' (twistMatrix (m : ℤ) (n : ℤ))) ≤ LinearMap.ker (siteHom t) := by
  rintro _ ⟨w, rfl⟩
  simpa [Matrix.toLin'_apply] using siteHom_twistMatrix t ht hmt w

/-- **The sites of the moiré cell are exactly `ZMod N`.**  The labelling descends
to the quotient of the layer lattice by the moiré sublattice, and there it is a
bijection. -/
theorem bijective_siteQuot {m n : ℕ} [NeZero N] (hN : (N : ℤ) = moireIndex m n)
    {t : ZMod N} (ht : t ^ 2 = t - 1) (hmt : (m : ZMod N) + n * t = 0) :
    Function.Bijective
      ((LinearMap.range (Matrix.toLin' (twistMatrix (m : ℤ) (n : ℤ)))).liftQ (siteHom t)
        (range_twistMatrix_le_ker_siteHom ht hmt)) := by
  have hmn : (m : ℤ) ≠ 0 ∨ (n : ℤ) ≠ 0 := by
    by_contra hcon
    push_neg at hcon
    rw [hcon.1, hcon.2] at hN
    simp [moireIndex] at hN
    exact (NeZero.ne N) (by exact_mod_cast hN)
  have hcard : Nat.card
      ((Fin 2 → ℤ) ⧸ (LinearMap.range (Matrix.toLin' (twistMatrix (m : ℤ) (n : ℤ))))) = N := by
    rw [card_moire_cell hmn, ← hN]
    simp
  have hfinite : Finite
      ((Fin 2 → ℤ) ⧸ (LinearMap.range (Matrix.toLin' (twistMatrix (m : ℤ) (n : ℤ))))) :=
    Nat.finite_of_card_ne_zero (by rw [hcard]; exact NeZero.ne N)
  refine (Nat.bijective_iff_surjective_and_card _).mpr ⟨?_, ?_⟩
  · intro x
    obtain ⟨v, hv⟩ := siteHom_surjective t x
    exact ⟨Submodule.Quotient.mk v, hv⟩
  · rw [hcard]
    simp [Nat.card_eq_fintype_card]

/-- For coprime indices such a label exists: `t = -m / n`. -/
theorem exists_siteLabel {m n : ℕ} (hmn : Nat.Coprime m n) {M : ℕ} (hM : M = m ^ 2 + m * n + n ^ 2) :
    ∃ t : ZMod M, t ^ 2 = t - 1 ∧ (m : ZMod M) + n * t = 0 := by
  subst hM
  set M := m ^ 2 + m * n + n ^ 2 with hMdef
  have hcop : Nat.Coprime n M := by
    have hsq : Nat.Coprime n (m ^ 2) := hmn.symm.pow_right 2
    have hrw : M = m ^ 2 + n * (m + n) := by rw [hMdef]; ring
    rw [hrw]
    exact (Nat.coprime_add_mul_left_right n (m ^ 2) (m + n)).mpr hsq
  have hu : (n : ZMod M) * ((n : ZMod M))⁻¹ = 1 := ZMod.coe_mul_inv_eq_one n hcop
  have hroot := rotationRoot_sq_add_self_add_one hmn (N := M) rfl
  refine ⟨-((m : ZMod M) * (n : ZMod M)⁻¹), by linear_combination hroot, ?_⟩
  linear_combination (-(m : ZMod M)) * hu

end Sites

/-! ## The published table

Six commensurate AA'-MoS2 bilayers.  Each row is an index pair `(m, n)`; the
columns are the total number of atoms `6N`, the number of sulfur atoms `4N`, the
number of sulfur atoms in each of the four sulfur planes `N`, and the number of
inequivalent sulfur sites in one such plane, `(N + 2) / 3`. -/

/-- The six index pairs of the reference table, with their reported counts:
`(m, n, atoms, sulfur, sulfur per plane, inequivalent sites per plane)`. -/
def mos2ReferenceRows : List (ℕ × ℕ × ℕ × ℕ × ℕ × ℕ) :=
  [(1, 2, 42, 28, 7, 3), (1, 3, 78, 52, 13, 5), (2, 3, 114, 76, 19, 7),
   (3, 4, 222, 148, 37, 13), (3, 5, 294, 196, 49, 17), (4, 5, 366, 244, 61, 21)]

/-- **The reference table.**  For every published row the index `N = m² + mn + n²`
is the number of sulfur atoms in one plane, the bilayer has `6N` atoms of which
`4N` are sulfur, the index is prime to three, and the number of inequivalent
sulfur sites in one plane is `(N + 2) / 3`. -/
theorem mos2_reference_table :
    ∀ row ∈ mos2ReferenceRows,
      let (m, n, atoms, sulfur, perPlane, sites) := row
      Nat.Coprime m n ∧ perPlane = m ^ 2 + m * n + n ^ 2 ∧ atoms = 6 * perPlane ∧
        sulfur = 4 * perPlane ∧ ¬ (3 ∣ perPlane) ∧ sites = (perPlane + 2) / 3 := by
  decide

/-- **The rotation orbits of a coprime index pair.**  Combining the two previous
results: for coprime `(m, n)` with `3 ∤ N` the sites of one atomic plane of the
moiré cell fall into `(N + 2) / 3` classes. -/
theorem card_rotationOrbits_of_coprime {m n N : ℕ} [NeZero N] (hN : N = m ^ 2 + m * n + n ^ 2)
    (hmn : Nat.Coprime m n) (h3 : ¬ (3 ∣ N)) :
    (rotationOrbits N ((m : ZMod N) * (n : ZMod N)⁻¹)).card = (N + 2) / 3 :=
  card_rotationOrbits h3 (rotationRoot_sq_add_self_add_one hmn hN)

/-- The inequivalent-site column of the table, row by row: the three-fold
rotation of each published moiré cell has exactly the published number of
orbits on one sulfur plane. -/
theorem mos2_reference_sites :
    (rotationOrbits 7 (((1 : ℕ) : ZMod 7) * ((2 : ℕ) : ZMod 7)⁻¹)).card = 3 ∧
    (rotationOrbits 13 (((1 : ℕ) : ZMod 13) * ((3 : ℕ) : ZMod 13)⁻¹)).card = 5 ∧
    (rotationOrbits 19 (((2 : ℕ) : ZMod 19) * ((3 : ℕ) : ZMod 19)⁻¹)).card = 7 ∧
    (rotationOrbits 37 (((3 : ℕ) : ZMod 37) * ((4 : ℕ) : ZMod 37)⁻¹)).card = 13 ∧
    (rotationOrbits 49 (((3 : ℕ) : ZMod 49) * ((5 : ℕ) : ZMod 49)⁻¹)).card = 17 ∧
    (rotationOrbits 61 (((4 : ℕ) : ZMod 61) * ((5 : ℕ) : ZMod 61)⁻¹)).card = 21 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    exact card_rotationOrbits_of_coprime (by norm_num) (by decide) (by decide)

end Cellstine
