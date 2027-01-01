import Mathlib

/-!
# The bounds behind the periodic searches in `core/geometry.py`

A crystal structure is a set of fractional coordinates read in a basis
`L : Matrix (Fin n) (Fin n) ℝ` whose *rows* are the Cartesian basis vectors, so a
site with fractional row `f` sits at `cartesian L f`.  Every periodic search in
the library -- the shortest image of a displacement, the enumeration of the
periodic images inside a cutoff, and the bucket grids used to match sites and to
list neighbours -- restricts an infinite or quadratic search to a small box, and
each restriction is an instance of one inequality:

`|f i| ≤ ‖cartesian L f‖ * ‖reciprocal L i‖`,

the Cauchy-Schwarz bound on the `i`-th fractional coordinate in terms of the
Cartesian length.  Since `‖reciprocal L i‖` is the reciprocal of the spacing of
the lattice planes normal to axis `i`, it says exactly that a displacement short
in Cartesian terms is short in fractional terms.

The file also records that the "minimum image convention" -- replacing each
fractional coordinate by its representative in `[-1/2, 1/2]` -- does *not* return
the shortest image in a hexagonal cell, which is why the library searches the box
instead of rounding.
-/

namespace Cellstine

open Finset

variable {n : ℕ}

/-! ## Euclidean length of a coordinate vector -/

/-- The Euclidean length of a coordinate vector. -/
noncomputable def euclidNorm (v : Fin n → ℝ) : ℝ := Real.sqrt (∑ i, v i ^ 2)

lemma euclidNorm_nonneg (v : Fin n → ℝ) : 0 ≤ euclidNorm v := Real.sqrt_nonneg _

/-- Only the zero vector has zero length. -/
lemma euclidNorm_eq_zero_iff {v : Fin n → ℝ} : euclidNorm v = 0 ↔ v = 0 := by
  have hnn : (0:ℝ) ≤ ∑ i, v i ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  rw [euclidNorm, Real.sqrt_eq_zero hnn]
  constructor
  · intro hsum
    funext i
    have := (Finset.sum_eq_zero_iff_of_nonneg
      (fun j (_ : j ∈ Finset.univ) => sq_nonneg (v j))).1 hsum i (Finset.mem_univ i)
    simpa [pow_eq_zero_iff] using this
  · intro hv
    simp [hv]

/-- Cauchy-Schwarz: a dot product is bounded by the product of the lengths. -/
lemma abs_dot_le_euclidNorm_mul (u v : Fin n → ℝ) :
    |∑ i, u i * v i| ≤ euclidNorm u * euclidNorm v := by
  have key : (∑ i, u i * v i) ^ 2 ≤ (∑ i, u i ^ 2) * ∑ i, v i ^ 2 :=
    Finset.sum_mul_sq_le_sq_mul_sq _ _ _
  have hu : (0:ℝ) ≤ ∑ i, u i ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hv : (0:ℝ) ≤ ∑ i, v i ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have := Real.sqrt_le_sqrt key
  rwa [Real.sqrt_sq_eq_abs, Real.sqrt_mul hu] at this

/-! ## Fractional and Cartesian coordinates -/

/-- The Cartesian coordinates of the fractional row `f` in the basis `L`. -/
def cartesian (L : Matrix (Fin n) (Fin n) ℝ) (f : Fin n → ℝ) : Fin n → ℝ :=
  fun j => ∑ i, f i * L i j

/-- The `i`-th reciprocal vector of `L`: the `i`-th column of `L⁻¹`.

Its length is the reciprocal of the spacing of the lattice planes normal to the
`i`-th axis, which is how `core/geometry.py` computes that spacing. -/
noncomputable def reciprocal (L : Matrix (Fin n) (Fin n) ℝ) (i : Fin n) : Fin n → ℝ :=
  fun j => L⁻¹ j i

lemma cartesian_sub (L : Matrix (Fin n) (Fin n) ℝ) (f g : Fin n → ℝ) :
    cartesian L (f - g) = cartesian L f - cartesian L g := by
  funext j
  simp [cartesian, Pi.sub_apply, sub_mul, Finset.sum_sub_distrib]

/-- A fractional coordinate is the dot product of the Cartesian vector with the
matching reciprocal vector. -/
theorem coord_eq_dot_reciprocal {L : Matrix (Fin n) (Fin n) ℝ} (hL : IsUnit L.det)
    (f : Fin n → ℝ) (i : Fin n) :
    f i = ∑ j, reciprocal L i j * cartesian L f j := by
  have hinv : L * L⁻¹ = 1 := Matrix.mul_nonsing_inv L hL
  calc
    f i = ∑ k, f k * (L * L⁻¹) k i := by
          simp [hinv, Matrix.one_apply, Finset.sum_ite_eq' Finset.univ i]
    _ = ∑ k, ∑ j, f k * (L k j * L⁻¹ j i) := by
          simp [Matrix.mul_apply, Finset.mul_sum]
    _ = ∑ j, reciprocal L i j * cartesian L f j := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun j _ => ?_
          simp [reciprocal, cartesian, Finset.mul_sum]
          exact Finset.sum_congr rfl fun k _ => by ring

/-! ## The reach bound -/

/-- **The reach bound.**  A fractional coordinate never exceeds the Cartesian
length times the length of the matching reciprocal vector.

Every enumeration of periodic images in `core/geometry.py` takes its range from
this inequality, which is why those enumerations provably miss nothing. -/
theorem abs_coord_le_euclidNorm_mul_reciprocal {L : Matrix (Fin n) (Fin n) ℝ}
    (hL : IsUnit L.det) (f : Fin n → ℝ) (i : Fin n) :
    |f i| ≤ euclidNorm (cartesian L f) * euclidNorm (reciprocal L i) := by
  rw [coord_eq_dot_reciprocal hL f i]
  calc |∑ j, reciprocal L i j * cartesian L f j|
      ≤ euclidNorm (reciprocal L i) * euclidNorm (cartesian L f) :=
        abs_dot_le_euclidNorm_mul _ _
    _ = euclidNorm (cartesian L f) * euclidNorm (reciprocal L i) := mul_comm _ _

/-- **The image box is exhaustive.**  If the shift `m` brings `f` within `r` in
Cartesian terms then every coordinate of `f - m` is at most `r / d i`, with
`d i = 1 / ‖reciprocal L i‖` the spacing of the planes normal to axis `i`.  A
search over that box therefore finds every image within `r`. -/
theorem abs_shift_le_of_cartesian_le {L : Matrix (Fin n) (Fin n) ℝ} (hL : IsUnit L.det)
    {f m : Fin n → ℝ} {r : ℝ} (h : euclidNorm (cartesian L (f - m)) ≤ r) (i : Fin n) :
    |f i - m i| ≤ r * euclidNorm (reciprocal L i) := by
  have base := abs_coord_le_euclidNorm_mul_reciprocal hL (f - m) i
  have := mul_le_mul_of_nonneg_right h (euclidNorm_nonneg (reciprocal L i))
  simpa [Pi.sub_apply] using base.trans this

/-- **The minimum-image search box.**  Any shift `m` at least as good as a first
guess `m₀` lies in the box that the guess defines, so searching that box around
the guess returns the true shortest image. -/
theorem abs_shift_le_of_le_guess {L : Matrix (Fin n) (Fin n) ℝ} (hL : IsUnit L.det)
    (f m₀ m : Fin n → ℝ)
    (h : euclidNorm (cartesian L (f - m)) ≤ euclidNorm (cartesian L (f - m₀))) (i : Fin n) :
    |f i - m i| ≤ euclidNorm (cartesian L (f - m₀)) * euclidNorm (reciprocal L i) :=
  abs_shift_le_of_cartesian_le hL h i

/-! ## Bucket grids -/

/-- Two reals within `1` of each other have floors within `1` of each other. -/
theorem abs_floor_sub_floor_le_one {a b : ℝ} (h : |a - b| ≤ 1) :
    |(⌊a⌋ : ℤ) - ⌊b⌋| ≤ 1 := by
  have hab : a - b ≤ 1 := (abs_le.mp h).2
  have hba : b - a ≤ 1 := by linarith [(abs_le.mp h).1]
  have h₁ : (⌊a⌋ : ℤ) - ⌊b⌋ ≤ 1 := by
    have step : (⌊a⌋ : ℤ) ≤ ⌊b + 1⌋ := Int.floor_le_floor (by linarith)
    rw [Int.floor_add_one] at step
    omega
  have h₂ : (⌊b⌋ : ℤ) - ⌊a⌋ ≤ 1 := by
    have step : (⌊b⌋ : ℤ) ≤ ⌊a + 1⌋ := Int.floor_le_floor (by linarith)
    rw [Int.floor_add_one] at step
    omega
  exact abs_le.mpr ⟨by linarith, by linarith⟩

/-- **The Cartesian cell list is exhaustive.**  Points within the pitch `p` of
each other fall in bucket indices differing by at most one along every axis, so
scanning the neighbouring buckets finds every point within `p`. -/
theorem abs_cartesian_bucket_diff_le_one {p : ℝ} (hp : 0 < p) {x y : Fin n → ℝ}
    (h : euclidNorm (x - y) ≤ p) (j : Fin n) :
    |(⌊x j / p⌋ : ℤ) - ⌊y j / p⌋| ≤ 1 := by
  have coord : |x j - y j| ≤ p := by
    have : (x j - y j) ^ 2 ≤ ∑ i, (x i - y i) ^ 2 :=
      Finset.single_le_sum (f := fun i => (x i - y i) ^ 2)
        (fun i _ => sq_nonneg _) (Finset.mem_univ j)
    have hsum : Real.sqrt ((x j - y j) ^ 2) ≤ euclidNorm (x - y) := by
      simpa [euclidNorm, Pi.sub_apply] using Real.sqrt_le_sqrt this
    rw [Real.sqrt_sq_eq_abs] at hsum
    exact hsum.trans h
  refine abs_floor_sub_floor_le_one ?_
  rw [div_sub_div_same, abs_div, abs_of_pos hp, div_le_one hp]
  exact coord

/-- **The fractional bucket grid is exhaustive.**  If the grid has `m i` buckets
along axis `i` and is no finer than the tolerance -- `m i * tol / d i ≤ 1`, which
is what `PeriodicSiteIndex` enforces by taking `m i = ⌊d i / tol⌋` -- then two
sites within `tol` in Cartesian distance land in bucket indices differing by at
most one, so the neighbouring buckets are the only ones worth reading. -/
theorem abs_fractional_bucket_diff_le_one {L : Matrix (Fin n) (Fin n) ℝ} (hL : IsUnit L.det)
    {f g : Fin n → ℝ} {tol : ℝ} {m : Fin n → ℕ} (i : Fin n) (hm : 0 < m i)
    (hfine : (m i : ℝ) * (tol * euclidNorm (reciprocal L i)) ≤ 1)
    (h : euclidNorm (cartesian L (f - g)) ≤ tol) :
    |(⌊f i * m i⌋ : ℤ) - ⌊g i * m i⌋| ≤ 1 := by
  have coord : |f i - g i| ≤ tol * euclidNorm (reciprocal L i) :=
    abs_shift_le_of_cartesian_le hL h i
  refine abs_floor_sub_floor_le_one ?_
  have hmpos : (0:ℝ) < (m i : ℝ) := by exact_mod_cast hm
  have : |f i * m i - g i * m i| = |f i - g i| * (m i : ℝ) := by
    rw [← sub_mul, abs_mul, abs_of_pos hmpos]
  rw [this]
  calc |f i - g i| * (m i : ℝ)
      ≤ (tol * euclidNorm (reciprocal L i)) * (m i : ℝ) :=
        mul_le_mul_of_nonneg_right coord (le_of_lt hmpos)
    _ = (m i : ℝ) * (tol * euclidNorm (reciprocal L i)) := mul_comm _ _
    _ ≤ 1 := hfine

/-! ## The shortest-vector screen

`minimum_image_displacements` and `bounded_minimum_image_squared` in
`core/geometry.py` do not run the box search on every row.  Write `c` for the
Cartesian vector of the `rint`-wrapped representative of a row and `L` for the
length of a shortest nonzero lattice vector.  Every other image of the row is
`c - s` with `s` a nonzero lattice vector, so the reverse triangle inequality
gives `‖c - s‖ ≥ ‖s‖ - ‖c‖ ≥ L - ‖c‖`.  Two consequences are what the code
screens with, and both are proved below:

* if `2‖c‖ ≤ L` then `c` *is* a shortest image, and no search is needed;
* if `‖c‖ < L - r` then no image of the row is within `r`, whatever `c` is.
-/

/-- The Euclidean norm as the norm of `EuclideanSpace ℝ (Fin n)`. -/
lemma euclidNorm_eq_norm (v : Fin n → ℝ) :
    euclidNorm v = ‖(WithLp.toLp 2 v : EuclideanSpace ℝ (Fin n))‖ := by
  rw [EuclideanSpace.norm_eq]
  simp [euclidNorm]

/-- The reverse triangle inequality for `euclidNorm`. -/
lemma sub_euclidNorm_le_euclidNorm_sub (u w : Fin n → ℝ) :
    euclidNorm w - euclidNorm u ≤ euclidNorm (u - w) := by
  simp only [euclidNorm_eq_norm]
  have hmap : (WithLp.toLp 2 (u - w) : EuclideanSpace ℝ (Fin n))
      = WithLp.toLp 2 u - WithLp.toLp 2 w := rfl
  rw [hmap, norm_sub_rev]
  exact norm_sub_norm_le _ _

/-- **The rounded representative is already the shortest image when it is short.**
If every nonzero lattice vector is at least `shortest` long and `c` is at most
half that, then no lattice shift can improve on `c`.  This is the test that lets
`minimum_image_displacements` return the rounded representative unchanged for
those rows. -/
theorem euclidNorm_le_of_two_mul_le_shortest {Lat : (Fin n → ℝ) → Prop} {shortest : ℝ}
    (hshort : ∀ s, Lat s → s ≠ 0 → shortest ≤ euclidNorm s)
    {c : Fin n → ℝ} (hc : 2 * euclidNorm c ≤ shortest) :
    ∀ s, Lat s → euclidNorm c ≤ euclidNorm (c - s) := by
  intro s hs
  by_cases hzero : s = 0
  · simp [hzero]
  · have hlen := hshort s hs hzero
    have := sub_euclidNorm_le_euclidNorm_sub c s
    linarith

/-- **A row that rounds far from every lattice point misses the radius.**  If
`c` is further than `r` from the origin and still closer than `shortest - r`,
then every image `c - s` is further than `r`.  This is the second screen of
`bounded_minimum_image_squared`: such a row cannot be a site match, and no search
is needed to rule it out. -/
theorem radius_lt_euclidNorm_sub_of_lt_shortest_sub {Lat : (Fin n → ℝ) → Prop} {shortest r : ℝ}
    (hshort : ∀ s, Lat s → s ≠ 0 → shortest ≤ euclidNorm s)
    {c : Fin n → ℝ} (hnear : r < euclidNorm c) (hfar : euclidNorm c < shortest - r) :
    ∀ s, Lat s → r < euclidNorm (c - s) := by
  intro s hs
  by_cases hzero : s = 0
  · simpa [hzero] using hnear
  · have hlen := hshort s hs hzero
    have := sub_euclidNorm_le_euclidNorm_sub c s
    linarith

/-- **Inside the radius the rounded length is the exact minimum image.**  With
`2 r < shortest`, a row whose rounded representative is within `r` has that
representative as its shortest image, so reporting `‖c‖` for it is exact. -/
theorem euclidNorm_le_of_le_radius {Lat : (Fin n → ℝ) → Prop} {shortest r : ℝ}
    (hshort : ∀ s, Lat s → s ≠ 0 → shortest ≤ euclidNorm s) (hr : 2 * r ≤ shortest)
    {c : Fin n → ℝ} (hc : euclidNorm c ≤ r) :
    ∀ s, Lat s → euclidNorm c ≤ euclidNorm (c - s) :=
  euclidNorm_le_of_two_mul_le_shortest hshort (by linarith)

/-! ## Rounding is not the minimum image -/

/-- The hexagonal cell of a two-dimensional honeycomb lattice, in units of its
lattice constant. -/
noncomputable def hexagonalCell : Matrix (Fin 2) (Fin 2) ℝ :=
  !![1, 0; -(1/2), Real.sqrt 3 / 2]

/-- **Rounding does not give the minimum image.**  For the fractional
displacement `(2/5, 3/5)` in a hexagonal cell, the "minimum image convention"
`f - round f = (2/5, -2/5)` is strictly longer than the image `f` itself.

This is the counterexample that the library's exact search is there to avoid:
the rounded representative is `√(12/7) ≈ 1.31` times too long here, and in the
three-dimensional cells of a real calculation the error is larger still. -/
theorem rounding_is_not_the_minimum_image :
    euclidNorm (cartesian hexagonalCell ![2/5, 3/5]) <
      euclidNorm (cartesian hexagonalCell ![2/5, -(2/5)]) := by
  have h3 : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  have hlong : cartesian hexagonalCell ![2/5, -(2/5)] = ![3/5, -(Real.sqrt 3 / 5)] := by
    funext j
    fin_cases j <;>
      · simp [cartesian, hexagonalCell, Fin.sum_univ_succ, Matrix.cons_val_zero,
          Matrix.cons_val_one]
        try ring
  have hshort : cartesian hexagonalCell ![2/5, 3/5] = ![1/10, 3 * Real.sqrt 3 / 10] := by
    funext j
    fin_cases j <;>
      · simp [cartesian, hexagonalCell, Fin.sum_univ_succ, Matrix.cons_val_zero,
          Matrix.cons_val_one]
        try ring
  rw [hlong, hshort]
  have hs : ∀ v : Fin 2 → ℝ, euclidNorm v = Real.sqrt (v 0 ^ 2 + v 1 ^ 2) := by
    intro v; simp [euclidNorm, Fin.sum_univ_succ]
  rw [hs, hs]
  refine Real.sqrt_lt_sqrt (by positivity) ?_
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
  nlinarith [h3, Real.sqrt_nonneg 3]

end Cellstine
