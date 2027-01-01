import Mathlib

/-!
# Merging the repeated corners of a Wigner–Seitz cell

`core/brillouin.py` builds the Wigner–Seitz cell by intersecting every triple of
the retained bisector planes and keeping the intersections that satisfy all the
half spaces.  A corner where more than three planes meet -- the six four-fold
corners of a rhombic dodecahedron, say -- is therefore produced once per triple
through it, and the copies differ in the last bits of every coordinate.  They
have to be merged, and comparing each point with its predecessor in a
lexicographic sort does *not* do it: the copies are interleaved with the other
points that share a coordinate, so a rhombic dodecahedron came out with twenty
vertices instead of fourteen.

The implementation now merges the *connected components* of the graph that joins
two computed points within a tolerance, and takes the mean of a component as its
representative.  This file says when that is exactly right.  Model the situation
as a true corner `v i` for each triple `i` and a computed point `p i` within `ε`
of it, with two different corners more than `tol + 2 ε` apart -- the geometric
separation of the vertices of the polytope, which is many orders of magnitude
above the rounding error.  Then:

* `Cellstine.Merge.linked_iff_true_eq` — a chain of tolerance steps joins two
  computed points exactly when they come from the same corner, so the components
  are precisely the corners.  Neither direction is automatic: a single step can
  join two points from the same corner (because `2 ε ≤ tol`), and no chain,
  however long, can leave a corner (because the separation exceeds `tol + 2 ε`).
* `Cellstine.Merge.dist_centroid_le` — the representative of a component is
  within `ε` of the corner, so merging does not move a vertex.

## Main results

* `Cellstine.Merge.linked_iff_true_eq`
* `Cellstine.Merge.dist_centroid_le`
-/

namespace Cellstine.Merge

open Finset

variable {ι : Type*} {E : Type*} [PseudoMetricSpace E]

/-- Two computed points are joined when they are within `tol` of each other. -/
def Close (p : ι → E) (tol : ℝ) (i j : ι) : Prop := dist (p i) (p j) ≤ tol

/-- The components of the merge: a chain of tolerance steps. -/
def Linked (p : ι → E) (tol : ℝ) : ι → ι → Prop := Relation.ReflTransGen (Close p tol)

theorem linked_refl (p : ι → E) (tol : ℝ) (i : ι) : Linked p tol i i :=
  Relation.ReflTransGen.refl

theorem linked_trans {p : ι → E} {tol : ℝ} {i j k : ι} (hij : Linked p tol i j)
    (hjk : Linked p tol j k) : Linked p tol i k :=
  Relation.ReflTransGen.trans hij hjk

/-- **The components are the corners.**  Under a separation of the true corners
that exceeds the tolerance plus twice the rounding error, a chain of tolerance
steps joins two computed points exactly when their corners agree. -/
theorem linked_iff_true_eq {p v : ι → E} {tol eps : ℝ}
    (hp : ∀ i, dist (p i) (v i) ≤ eps) (heps : 2 * eps ≤ tol)
    (hsep : ∀ i j, v i ≠ v j → tol + 2 * eps < dist (v i) (v j)) (i j : ι) :
    Linked p tol i j ↔ v i = v j := by
  constructor
  · intro h
    induction h with
    | refl => rfl
    | tail _ hstep ih =>
        rename_i b c _
        refine ih.trans ?_
        by_contra hne
        have hbound : dist (v b) (v c) ≤ dist (v b) (p b) + dist (p b) (p c) + dist (p c) (v c) := by
          calc dist (v b) (v c) ≤ dist (v b) (p c) + dist (p c) (v c) := dist_triangle _ _ _
            _ ≤ (dist (v b) (p b) + dist (p b) (p c)) + dist (p c) (v c) := by
                gcongr
                exact dist_triangle _ _ _
            _ = dist (v b) (p b) + dist (p b) (p c) + dist (p c) (v c) := rfl
        have hb : dist (v b) (p b) ≤ eps := by rw [dist_comm]; exact hp b
        have hc : dist (p c) (v c) ≤ eps := hp c
        have := hsep b c hne
        have hstep' : dist (p b) (p c) ≤ tol := hstep
        linarith
  · intro h
    refine Relation.ReflTransGen.single ?_
    have : dist (p i) (p j) ≤ dist (p i) (v i) + dist (v j) (p j) := by
      calc dist (p i) (p j) ≤ dist (p i) (v i) + dist (v i) (p j) := dist_triangle _ _ _
        _ = dist (p i) (v i) + dist (v j) (p j) := by rw [h]
    have hi : dist (p i) (v i) ≤ eps := hp i
    have hj : dist (v j) (p j) ≤ eps := by rw [dist_comm]; exact hp j
    show dist (p i) (p j) ≤ tol
    linarith

/-- **Merging does not move a vertex.**  The representative of a component --
the mean of the computed points in it, which all carry the same corner -- is
within the rounding error of that corner. -/
theorem dist_centroid_le {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
    {p v : ι → F} {eps : ℝ} {s : Finset ι} {c : F}
    (hs : s.Nonempty) (hp : ∀ i, dist (p i) (v i) ≤ eps) (hv : ∀ i ∈ s, v i = c) :
    dist ((s.card : ℝ)⁻¹ • ∑ i ∈ s, p i) c ≤ eps := by
  have hcard : (0 : ℝ) < (s.card : ℝ) := by
    exact_mod_cast Finset.card_pos.mpr hs
  have hsplit : ∑ i ∈ s, (p i - c) = (∑ i ∈ s, p i) - (s.card : ℝ) • c := by
    rw [Finset.sum_sub_distrib, Finset.sum_const, Nat.cast_smul_eq_nsmul]
  have hsum : (s.card : ℝ)⁻¹ • ∑ i ∈ s, p i - c
      = (s.card : ℝ)⁻¹ • ∑ i ∈ s, (p i - c) := by
    rw [hsplit, smul_sub, smul_smul, inv_mul_cancel₀ (ne_of_gt hcard), one_smul]
  have hbound : ‖∑ i ∈ s, (p i - c)‖ ≤ (s.card : ℝ) * eps := by
    calc ‖∑ i ∈ s, (p i - c)‖ ≤ ∑ i ∈ s, ‖p i - c‖ := norm_sum_le _ _
      _ ≤ ∑ _i ∈ s, eps := by
          refine Finset.sum_le_sum ?_
          intro i hi
          have := hp i
          rw [dist_eq_norm] at this
          rw [← hv i hi]
          exact this
      _ = (s.card : ℝ) * eps := by rw [Finset.sum_const, nsmul_eq_mul]
  rw [dist_eq_norm, hsum, norm_smul]
  rw [Real.norm_eq_abs, abs_of_pos (by positivity : (0 : ℝ) < (s.card : ℝ)⁻¹)]
  rw [inv_mul_le_iff₀ hcard]
  exact hbound

end Cellstine.Merge
