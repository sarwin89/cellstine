import Mathlib

/-!
# The neighbour cutoff of the interstitial search in `core/voids.py`

`find_void_sites` enumerates the vertices of the Voronoi diagram of the atoms:
centres of spheres that touch four atoms and contain none.  It only ever looks
at atoms lying within a *neighbour cutoff* of each other, so the cutoff has to
be chosen so that no vertex can hide outside it.  Two facts make that choice
safe, and both are proved here.

* **A void of radius `r` is spanned by atoms at most `2 r` apart**
  (`Cellstine.dist_le_two_mul_of_dist_eq`).  The four atoms on the empty sphere
  are all at distance `r` from its centre, so the triangle inequality keeps
  every pair inside a diameter.  Hence a cutoff of twice any upper bound on the
  largest empty-sphere radius -- the *covering radius* of the periodic atom set
  -- is enough.

* **Grid sampling bounds the covering radius**
  (`Cellstine.infDist_le_of_sampled` with `Cellstine.exists_grid_node_dist_le`).
  The distance to the nearest atom is a `1`-Lipschitz function of position, so
  its largest sampled value plus the sampling step is an upper bound on its true
  maximum.  For a grid of `n i` equally spaced nodes along each cell vector
  `a i` the step is at most `∑ i, ‖a i‖ / (2 * n i)`, half the diagonal of one
  grid box.

Together: sampling on the grid, adding half the box diagonal, and doubling gives
a cutoff that provably cannot lose a void.  A heuristic multiple of the shortest
interatomic distance gives no such guarantee, and a cell holding two nearly
touching atoms beside a wide hollow is exactly where it fails.
-/

namespace Cellstine

open Finset

section EmptySphere

variable {V : Type*} [PseudoMetricSpace V]

/-- Two atoms touching the same empty sphere lie within one diameter of each
other.  This is what lets the search enumerate candidate tetrahedra from
mutually close neighbours only. -/
theorem dist_le_two_mul_of_dist_eq {c p q : V} {r : ℝ}
    (hp : dist p c = r) (hq : dist q c = r) : dist p q ≤ 2 * r := by
  calc dist p q ≤ dist p c + dist c q := dist_triangle _ _ _
    _ = 2 * r := by rw [hp, dist_comm c q, hq]; ring

/-- The distance to the nearest atom is `1`-Lipschitz, so a value sampled at a
nearby node bounds it up to the sampling step.  Taking the largest sampled value
turns this into an upper bound on the covering radius. -/
theorem infDist_le_of_sampled (S : Set V) {x g : V} {step sampled : ℝ}
    (hxg : dist x g ≤ step) (hg : Metric.infDist g S ≤ sampled) :
    Metric.infDist x S ≤ sampled + step :=
  le_trans Metric.infDist_le_infDist_add_dist (add_le_add hg hxg)

end EmptySphere

section Grid

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- Every point of a cell is within half a grid-box diagonal of a node of the
half-offset grid with `n i` divisions along the cell vector `a i`.

The nodes are the points `∑ i, ((k i + 1/2) / n i) • a i` with `k i` an integer,
which is the grid `core/voids.py` samples: cell-centred along every axis, so it
tiles the cell periodically. -/
theorem exists_grid_node_dist_le {ι : Type*} [Fintype ι] (a : ι → V) (n : ι → ℕ)
    (hn : ∀ i, 0 < n i) (t : ι → ℝ) :
    ∃ k : ι → ℤ,
      ‖(∑ i, t i • a i) - ∑ i, (((k i : ℝ) + 1 / 2) / (n i : ℝ)) • a i‖
        ≤ ∑ i, ‖a i‖ / (2 * (n i : ℝ)) := by
  classical
  refine ⟨fun i => round (t i * (n i : ℝ) - 1 / 2), ?_⟩
  set k : ι → ℤ := fun i => round (t i * (n i : ℝ) - 1 / 2) with hk
  have split :
      (∑ i, t i • a i) - ∑ i, (((k i : ℝ) + 1 / 2) / (n i : ℝ)) • a i
        = ∑ i, (t i - ((k i : ℝ) + 1 / 2) / (n i : ℝ)) • a i := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => (sub_smul _ _ _).symm
  rw [split]
  refine le_trans (norm_sum_le _ _) (Finset.sum_le_sum ?_)
  intro i _
  have hpos : (0 : ℝ) < (n i : ℝ) := by exact_mod_cast hn i
  have hround : |t i * (n i : ℝ) - 1 / 2 - (k i : ℝ)| ≤ 1 / 2 :=
    abs_sub_round (t i * (n i : ℝ) - 1 / 2)
  have hcoeff : |t i - ((k i : ℝ) + 1 / 2) / (n i : ℝ)| ≤ 1 / (2 * (n i : ℝ)) := by
    have hrewrite :
        t i - ((k i : ℝ) + 1 / 2) / (n i : ℝ)
          = (t i * (n i : ℝ) - 1 / 2 - (k i : ℝ)) / (n i : ℝ) := by
      field_simp
      ring
    rw [hrewrite, abs_div, abs_of_pos hpos, div_le_div_iff₀ hpos (by positivity)]
    nlinarith [hround, hpos]
  rw [norm_smul, Real.norm_eq_abs]
  have hnorm : (0 : ℝ) ≤ ‖a i‖ := norm_nonneg _
  calc |t i - ((k i : ℝ) + 1 / 2) / (n i : ℝ)| * ‖a i‖
      ≤ (1 / (2 * (n i : ℝ))) * ‖a i‖ := by
        exact mul_le_mul_of_nonneg_right hcoeff hnorm
    _ = ‖a i‖ / (2 * (n i : ℝ)) := by ring

end Grid

end Cellstine
