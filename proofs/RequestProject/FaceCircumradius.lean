import Mathlib

/-!
# The face bound behind the interstitial search in `core/voids.py`

An interstitial site is the centre of a sphere that touches four atoms and
contains none, i.e. the circumcentre of a Delaunay tetrahedron whose
circumradius is at most the largest interstitial radius `radius_cap` that the
search is looking for.  The search enumerates candidate tetrahedra as an anchor
atom together with triples of its neighbours, and it has to keep that
enumeration small.

The bound it uses is the one proved here: **a face of a tetrahedron never needs
a bigger circle than the tetrahedron needs a sphere.**  A face lies on the
circumsphere, so its circumcircle is a circle *on* that sphere and its radius is
at most the sphere's.  A pair of neighbours whose triangle with the anchor
already has a circumradius above `radius_cap` therefore cannot belong to any
admissible tetrahedron, and dropping it loses nothing.

The statement below is phrased for the circumcentre as an affine combination of
the vertices, which is what "the centre lies in the plane of the face" means.
-/

namespace Cellstine

open Finset RealInnerProductSpace

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- The centre of a circle through points that also lie on a sphere is the
orthogonal foot of the sphere's centre: the vector joining the two centres is
perpendicular to every radius of the circle. -/
theorem inner_centre_sub_centre_eq_zero {k : ℕ} (p : Fin k → V) (w : Fin k → ℝ)
    (hw : ∑ i, w i = 1) {o c : V} (ho : o = ∑ i, w i • p i) {r R : ℝ}
    (hr : ∀ i, ‖p i - o‖ = r) (hR : ∀ i, ‖p i - c‖ = R) (i : Fin k) :
    ⟪p i - o, c - o⟫ = 0 := by
  -- Expanding `‖p i - c‖²` around `o` shows the inner product is the same for
  -- every vertex; the affine combination then forces that common value to zero.
  have key : ∀ j, ⟪p j - o, c - o⟫ = (r ^ 2 + ‖c - o‖ ^ 2 - R ^ 2) / 2 := by
    intro j
    have expand : ‖p j - c‖ ^ 2 = ‖p j - o‖ ^ 2 - 2 * ⟪p j - o, c - o⟫ + ‖c - o‖ ^ 2 := by
      have split : p j - c = (p j - o) - (c - o) := by abel
      rw [split, norm_sub_sq_real]
    rw [hr j, hR j] at expand
    linarith
  have zero : ⟪(0 : V), c - o⟫ = (r ^ 2 + ‖c - o‖ ^ 2 - R ^ 2) / 2 := by
    have hsum : ∑ j, w j • (p j - o) = 0 := by
      simp [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, hw, ← ho]
    calc ⟪(0 : V), c - o⟫ = ⟪∑ j, w j • (p j - o), c - o⟫ := by rw [hsum]
      _ = ∑ j, w j * ⟪p j - o, c - o⟫ := by
            simp [sum_inner, real_inner_smul_left]
      _ = ∑ j, w j * ((r ^ 2 + ‖c - o‖ ^ 2 - R ^ 2) / 2) := by
            exact Finset.sum_congr rfl fun j _ => by rw [key j]
      _ = (r ^ 2 + ‖c - o‖ ^ 2 - R ^ 2) / 2 := by
            rw [← Finset.sum_mul, hw, one_mul]
  rw [key i, ← zero, inner_zero_left]

/-- **A face never needs a bigger circle than the body needs a sphere.**

If the points `p` lie on a sphere of radius `R` about `c`, and also on a sphere
of radius `r` about a centre `o` that is an affine combination of them -- that
is, `r` is the circumradius of the points inside their own affine span -- then
`r ≤ R`.

For the interstitial search this is the statement that the circumradius of the
triangle formed by the anchor and two of its neighbours bounds from below the
circumradius of every tetrahedron built on that triangle. -/
theorem circumradius_le_of_cospherical {k : ℕ} (p : Fin k → V) (w : Fin k → ℝ)
    (hw : ∑ i, w i = 1) {o c : V} (ho : o = ∑ i, w i • p i) {r R : ℝ}
    (hr : ∀ i, ‖p i - o‖ = r) (hR : ∀ i, ‖p i - c‖ = R) (i : Fin k) :
    r ≤ R := by
  have hperp := inner_centre_sub_centre_eq_zero p w hw ho hr hR i
  have pythagoras : R ^ 2 = r ^ 2 + ‖c - o‖ ^ 2 := by
    have expand : ‖p i - c‖ ^ 2 = ‖p i - o‖ ^ 2 - 2 * ⟪p i - o, c - o⟫ + ‖c - o‖ ^ 2 := by
      have split : p i - c = (p i - o) - (c - o) := by abel
      rw [split, norm_sub_sq_real]
    rw [hr i, hR i, hperp] at expand
    linarith
  have hr0 : 0 ≤ r := hr i ▸ norm_nonneg _
  have hR0 : 0 ≤ R := hR i ▸ norm_nonneg _
  nlinarith [sq_nonneg ‖c - o‖, sq_nonneg (R - r)]

/-- The same bound for the concrete situation of the interstitial search: three
atoms of a face and a fourth atom, all at distance `R` from the centre of the
empty sphere.  The circumradius `r` of the face is at most `R`, so a face whose
circumradius exceeds the search's radius cap can be discarded. -/
theorem face_circumradius_le_sphere_radius (p₁ p₂ p₃ : V) (w : Fin 3 → ℝ)
    (hw : ∑ i, w i = 1) {o c : V} (ho : o = ∑ i, w i • ![p₁, p₂, p₃] i) {r R : ℝ}
    (hr : ∀ i, ‖![p₁, p₂, p₃] i - o‖ = r) (hR : ∀ i, ‖![p₁, p₂, p₃] i - c‖ = R) :
    r ≤ R :=
  circumradius_le_of_cospherical _ w hw ho hr hR 0

end Cellstine
