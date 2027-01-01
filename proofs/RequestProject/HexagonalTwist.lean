import Mathlib

/-!
# The commensurate twists of a hexagonal bilayer

`tests/test_moire_graphene_twist_series.py` measures the unstrained moire search
against the closed form for commensurate rotations of a honeycomb bilayer: for
integers `m`, `n` the rotation that carries `u = m a₁ + n a₂` onto
`w = n a₁ + m a₂` is commensurate, its cosine is

    (4 m n - m² - n²) / (2 (m² - m n + n²)),

and the coincidence cell holds `Q = m² - m n + n²` primitive cells, so it is
`a √Q` long.  Those are the numbers `moire find` reports for graphene on
graphene, and this file proves them.

* `Cellstine.HexTwist.dotProduct_latVec` — the Gram form of a hexagonal lattice:
  the vector with coordinates `(m, n)` has squared length `a² Q`.  Swapping the
  coordinates leaves `Q` alone (`Cellstine.HexTwist.hexIndex_symm`), so `u` and
  `w` are two lattice vectors of the *same* length and a rotation carries one
  onto the other.
* `Cellstine.HexTwist.twistCos_eq` — the cosine of the angle between them is the
  closed form above.
* `Cellstine.HexTwist.twistMatrix_mulVec`, `Cellstine.HexTwist.twistMatrix_gram`,
  `Cellstine.HexTwist.twistMatrix_det` — that rotation is `1 / Q` times an
  *integer* matrix in the lattice basis, it preserves the Gram form and its
  determinant is one.  Being integral is commensurability: the rotation maps the
  sublattice `Q Λ` into `Λ`.
* `Cellstine.HexTwist.coincidence_mulVec`, `Cellstine.HexTwist.coincidence_det` —
  the two vectors `w` and its 60 degree rotation are images of lattice vectors,
  so they lie in the rotated lattice as well as in `Λ`, and they span a
  sublattice of index exactly `Q`: a hexagonal cell of side `a √Q`, which is the
  cell the search reports.

## Main results

* `Cellstine.HexTwist.dotProduct_latVec`, `Cellstine.HexTwist.twistCos_eq`
* `Cellstine.HexTwist.twistMatrix_mulVec`, `Cellstine.HexTwist.twistMatrix_gram`
* `Cellstine.HexTwist.coincidence_mulVec`, `Cellstine.HexTwist.coincidence_det`
-/

namespace Cellstine.HexTwist

open Matrix

/-- The first basis vector of a hexagonal plane lattice of constant `a`. -/
noncomputable def a₁ (a : ℝ) : Fin 2 → ℝ := ![a, 0]

/-- The second basis vector, at 120 degrees from the first. -/
noncomputable def a₂ (a : ℝ) : Fin 2 → ℝ := ![-a / 2, a * Real.sqrt 3 / 2]

/-- The lattice vector with integer coordinates `(m, n)`. -/
noncomputable def latVec (a : ℝ) (m n : ℤ) : Fin 2 → ℝ :=
  (m : ℝ) • a₁ a + (n : ℝ) • a₂ a

/-- The coincidence index `Q = m² - m n + n²` of the twist built from `(m, n)`. -/
def hexIndex (m n : ℤ) : ℤ := m ^ 2 - m * n + n ^ 2

theorem hexIndex_symm (m n : ℤ) : hexIndex n m = hexIndex m n := by
  simp only [hexIndex]; ring

theorem hexIndex_nonneg (m n : ℤ) : 0 ≤ hexIndex m n := by
  simp only [hexIndex]
  nlinarith [sq_nonneg (2 * m - n), sq_nonneg n]

theorem hexIndex_eq_zero_iff (m n : ℤ) : hexIndex m n = 0 ↔ m = 0 ∧ n = 0 := by
  constructor
  · intro h
    simp only [hexIndex] at h
    have hn : n = 0 := by nlinarith [sq_nonneg (2 * m - n), sq_nonneg n]
    subst hn
    refine ⟨?_, rfl⟩
    have : m ^ 2 = 0 := by simpa [hexIndex] using h
    exact pow_eq_zero_iff (n := 2) (by norm_num) |>.mp this
  · rintro ⟨rfl, rfl⟩
    simp [hexIndex]

theorem sqrt_three_sq : Real.sqrt 3 * Real.sqrt 3 = 3 :=
  Real.mul_self_sqrt (by norm_num)

/-- **The Gram form of the hexagonal lattice.**  The squared length of the
lattice vector `(m, n)` is `a² (m² - m n + n²)`. -/
theorem dotProduct_latVec (a : ℝ) (m n : ℤ) :
    latVec a m n ⬝ᵥ latVec a m n = a ^ 2 * (hexIndex m n : ℝ) := by
  simp only [latVec, a₁, a₂, hexIndex, dotProduct, Fin.sum_univ_two, Pi.add_apply, Pi.smul_apply,
    Matrix.cons_val_zero, Matrix.cons_val_one, smul_eq_mul]
  push_cast
  nlinarith [sqrt_three_sq]

/-- The bilinear form the lattice carries, in coordinates. -/
theorem dotProduct_latVec_pair (a : ℝ) (p q p' q' : ℤ) :
    2 * (latVec a p q ⬝ᵥ latVec a p' q')
      = a ^ 2 * ((2 * p * p' - p * q' - q * p' + 2 * q * q' : ℤ) : ℝ) := by
  simp only [latVec, a₁, a₂, dotProduct, Fin.sum_univ_two, Pi.add_apply, Pi.smul_apply,
    Matrix.cons_val_zero, Matrix.cons_val_one, smul_eq_mul]
  push_cast
  linear_combination ((q : ℝ) * (q' : ℝ) * a ^ 2 / 2) * sqrt_three_sq

/-- Swapping the coordinates keeps the length: `u = m a₁ + n a₂` and
`w = n a₁ + m a₂` are equally long, so a rotation carries one onto the other. -/
theorem dotProduct_latVec_swap (a : ℝ) (m n : ℤ) :
    latVec a n m ⬝ᵥ latVec a n m = latVec a m n ⬝ᵥ latVec a m n := by
  rw [dotProduct_latVec, dotProduct_latVec, hexIndex_symm]

/-- **The closed form for the commensurate twist angle.**  The cosine of the
angle between `u` and `w` is `(4 m n - m² - n²) / (2 (m² - m n + n²))`. -/
theorem twistCos_eq (a : ℝ) {m n : ℤ} (ha : a ≠ 0) (h : hexIndex m n ≠ 0) :
    (latVec a m n ⬝ᵥ latVec a n m) / (latVec a m n ⬝ᵥ latVec a m n)
      = ((4 * m * n - m ^ 2 - n ^ 2 : ℤ) : ℝ) / (2 * (hexIndex m n : ℝ)) := by
  have hQ : (hexIndex m n : ℝ) ≠ 0 := Int.cast_ne_zero.mpr h
  have hpair := dotProduct_latVec_pair a m n n m
  have hnorm := dotProduct_latVec a m n
  have ha2 : a ^ 2 ≠ 0 := pow_ne_zero _ ha
  rw [hnorm]
  have hnum : latVec a m n ⬝ᵥ latVec a n m
      = a ^ 2 * ((4 * m * n - m ^ 2 - n ^ 2 : ℤ) : ℝ) / 2 := by
    have : 2 * (latVec a m n ⬝ᵥ latVec a n m)
        = a ^ 2 * ((4 * m * n - m ^ 2 - n ^ 2 : ℤ) : ℝ) := by
      rw [hpair]; push_cast; ring
    linarith
  rw [hnum]
  field_simp

/-! ### The twist in the lattice basis -/

/-- `Q` times the twist, written in the lattice basis.  It is an **integer**
matrix, which is exactly what makes the twist commensurate: the rotation carries
the sublattice `Q Λ` into `Λ`. -/
def twistMatrix (m n : ℤ) : Matrix (Fin 2) (Fin 2) ℤ :=
  !![2 * m * n - n ^ 2, n ^ 2 - m ^ 2; m ^ 2 - n ^ 2, 2 * m * n - m ^ 2]

/-- The twist is orientation preserving: the determinant of `Q` times it is
`Q²`. -/
theorem twistMatrix_det (m n : ℤ) : (twistMatrix m n).det = hexIndex m n ^ 2 := by
  simp only [twistMatrix, hexIndex, Matrix.det_fin_two_of]
  ring

/-- **The twist is an isometry.**  It preserves the Gram form of the lattice --
scaled by the `Q` it was multiplied by -- so it really is a rotation and not a
general linear map. -/
theorem twistMatrix_gram (m n : ℤ) (v : Fin 2 → ℤ) :
    hexIndex ((twistMatrix m n).mulVec v 0) ((twistMatrix m n).mulVec v 1)
      = hexIndex m n ^ 2 * hexIndex (v 0) (v 1) := by
  simp only [twistMatrix, hexIndex, mulVec, dotProduct, Fin.sum_univ_two, Matrix.of_apply,
    Matrix.cons_val_zero, Matrix.cons_val_one]
  ring

/-- **The defining property.**  The twist carries the lattice vector `(m, n)`
onto `(n, m)`, the equally long vector of the swapped coordinates. -/
theorem twistMatrix_mulVec (m n : ℤ) :
    (twistMatrix m n).mulVec ![m, n] = hexIndex m n • ![n, m] := by
  funext i
  fin_cases i <;>
    simp only [twistMatrix, hexIndex, mulVec, dotProduct, Fin.sum_univ_two, Matrix.of_apply,
      Matrix.cons_val_zero, Matrix.cons_val_one, Pi.smul_apply, smul_eq_mul, Fin.isValue,
      Fin.zero_eta, Fin.mk_one] <;> ring

/-- The 60 degree rotation of the lattice sends `(m, n)` to `(m - n, m)`, and the
twist carries that onto `(n - m, n)`.  So the 60 degree rotation of `w` is also
an image of a lattice vector, and therefore lies in the rotated lattice too. -/
theorem coincidence_mulVec (m n : ℤ) :
    (twistMatrix m n).mulVec ![m - n, m] = hexIndex m n • ![n - m, n] := by
  funext i
  fin_cases i <;>
    simp only [twistMatrix, hexIndex, mulVec, dotProduct, Fin.sum_univ_two, Matrix.of_apply,
      Matrix.cons_val_zero, Matrix.cons_val_one, Pi.smul_apply, smul_eq_mul, Fin.isValue,
      Fin.zero_eta, Fin.mk_one] <;> ring

/-- **The coincidence cell.**  The vectors `w = (n, m)` and its 60 degree
rotation `(n - m, n)` span a sublattice of index exactly `Q`, and by
`Cellstine.HexTwist.dotProduct_latVec` each of them is `a √Q` long: this is the
moire cell the search reports. -/
theorem coincidence_det (m n : ℤ) :
    (Matrix.of ![![n, m], ![n - m, n]]).det = hexIndex m n := by
  simp only [Matrix.det_fin_two, hexIndex, Matrix.of_apply, Matrix.cons_val_zero,
    Matrix.cons_val_one]
  ring

theorem coincidence_length (a : ℝ) (m n : ℤ) :
    latVec a n m ⬝ᵥ latVec a n m = a ^ 2 * (hexIndex m n : ℝ) ∧
      latVec a (n - m) n ⬝ᵥ latVec a (n - m) n = a ^ 2 * (hexIndex m n : ℝ) := by
  refine ⟨by rw [dotProduct_latVec, hexIndex_symm], ?_⟩
  rw [dotProduct_latVec]
  congr 1
  simp only [hexIndex]
  push_cast
  ring

end Cellstine.HexTwist
