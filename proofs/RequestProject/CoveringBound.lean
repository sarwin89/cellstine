import Mathlib

/-!
# The branch-and-bound covering-radius sweep of `core/voids.py`

`find_void_sites` needs an upper bound on the *covering radius* of the atoms --
the radius of the largest empty sphere -- because twice that bound is the
neighbour cutoff that makes its enumeration of Voronoi vertices complete
(`RequestProject/CoveringRadius.lean`).  A bound that is merely valid is not
enough: the cutoff it sets is what the enumeration pays for, so the bound has to
be tight as well, and tightening it by sampling on an ever finer uniform grid
costs a cube of probes per halving.

`_bulk_covering_radius_bound` therefore refines adaptively.  The cell is cut
into boxes; the distance to the nearest atom is evaluated at each box centre;
the largest value seen is a lower bound on the maximum, and a box whose own
bound does not beat that lower bound is dropped without ever being refined.  The
surviving boxes are cut into `2 ^ dim` children and the round repeats.  This
file proves the three facts that make that sound.

* **A box is bounded by its centre** (`Cellstine.le_of_mem_box`,
  `Cellstine.infDist_le_of_mem_box`).  The distance to the nearest atom is
  `1`-Lipschitz, so it exceeds its value at the centre of a box by at most the
  *reach* of the box -- the distance from the centre to the furthest point of
  it.

* **The reach is attained at a corner** (`Cellstine.exists_corner_bound`,
  `Cellstine.norm_le_corner_sup`).  This is what `_grid_box_reach` computes: the
  largest of `‖∑ ±e i / 2‖` over the `2 ^ dim` sign patterns.  Bounding the
  reach by `∑ ‖e i‖ / 2` instead, as the triangle inequality allows, overstates
  it by up to `√dim` and that overstatement goes straight into the cutoff.

* **Pruning and subdividing lose nothing** (`Cellstine.mem_subdivision`,
  `Cellstine.branch_and_bound_sound`).  The `2 ^ dim` children of a box cover
  it, and a box dropped because its bound did not beat the running lower bound
  cannot contain a value above the number finally reported -- whichever round
  the sweep stops in, and however early it is stopped by its probe budget.
-/

namespace Cellstine

open Finset

section Lipschitz

variable {V : Type*} [PseudoMetricSpace V]

/-- A `1`-Lipschitz function is bounded on a box by its value at the centre plus
the reach of the box.  This is the per-box bound the sweep prunes with. -/
theorem le_of_mem_box {f : V → ℝ} (hf : LipschitzWith 1 f) {c x : V} {r : ℝ}
    (hx : dist x c ≤ r) : f x ≤ f c + r := by
  have h := hf.dist_le_mul x c
  rw [NNReal.coe_one, one_mul, Real.dist_eq] at h
  have : f x - f c ≤ r := le_trans (le_trans (le_abs_self _) h) hx
  linarith

/-- The distance to the nearest atom is bounded, over a whole box, by its value
at the centre plus the reach.  The distance function is `1`-Lipschitz whatever
the atoms are, so no assumption on them is needed. -/
theorem infDist_le_of_mem_box (S : Set V) {c x : V} {r : ℝ} (hx : dist x c ≤ r) :
    Metric.infDist x S ≤ Metric.infDist c S + r :=
  le_trans Metric.infDist_le_infDist_add_dist (by gcongr)

end Lipschitz

section Corners

variable {ι : Type*} [DecidableEq ι] {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- Every point of a box is at most as far from the centre as some corner is.

Writing a point of the box as `∑ u i • v i` with `|u i| ≤ 1/2` -- so `v i` is
the `i`-th edge vector of the box -- there is a sign pattern `σ` whose corner
`∑ σ i • v i` is at least as far out.  The proof is the usual convexity
argument, one coordinate at a time: with the others fixed, `t ↦ ‖w + t • v‖` is
convex, so on an interval it is largest at an endpoint. -/
theorem exists_corner_bound (s : Finset ι) (v : ι → V) (u : ι → ℝ)
    (hu : ∀ i ∈ s, |u i| ≤ 1 / 2) (w : V) :
    ∃ σ : ι → ℝ, (∀ i ∈ s, σ i = 1 / 2 ∨ σ i = -(1 / 2)) ∧
      ‖w + ∑ i ∈ s, u i • v i‖ ≤ ‖w + ∑ i ∈ s, σ i • v i‖ := by
  classical
  induction s using Finset.induction generalizing w with
  | empty => exact ⟨fun _ => 1 / 2, by simp, by simp⟩
  | @insert a s ha ih =>
      obtain ⟨σ, hσ, hle⟩ := ih (fun i hi => hu i (Finset.mem_insert_of_mem hi)) (w + u a • v a)
      set W : V := w + ∑ i ∈ s, σ i • v i with hW
      have hua : |u a| ≤ 1 / 2 := hu a (Finset.mem_insert_self a s)
      have hstep : ‖W + u a • v a‖ ≤ max ‖W + (1/2 : ℝ) • v a‖ ‖W + (-(1/2) : ℝ) • v a‖ := by
        obtain ⟨h1', h2'⟩ := abs_le.1 hua
        set l : ℝ := u a + 1 / 2 with hl
        have hl0 : 0 ≤ l := by simp only [hl]; linarith
        have hl1 : l ≤ 1 := by simp only [hl]; linarith
        have hcomb : W + u a • v a
            = l • (W + (1/2 : ℝ) • v a) + (1 - l) • (W + (-(1/2) : ℝ) • v a) := by
          rw [hl]; module
        rw [hcomb]
        refine le_trans (norm_add_le _ _) ?_
        rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg hl0,
          abs_of_nonneg (by linarith : (0:ℝ) ≤ 1 - l)]
        have h1 : ‖W + (1/2 : ℝ) • v a‖ ≤ max ‖W + (1/2 : ℝ) • v a‖ ‖W + (-(1/2) : ℝ) • v a‖ :=
          le_max_left _ _
        have h2 : ‖W + (-(1/2) : ℝ) • v a‖ ≤ max ‖W + (1/2 : ℝ) • v a‖ ‖W + (-(1/2) : ℝ) • v a‖ :=
          le_max_right _ _
        nlinarith
      have key : ∀ c : ℝ, (c = 1/2 ∨ c = -(1/2)) → ‖W + u a • v a‖ ≤ ‖W + c • v a‖ →
          ∃ τ : ι → ℝ, (∀ i ∈ insert a s, τ i = 1 / 2 ∨ τ i = -(1 / 2)) ∧
            ‖w + ∑ i ∈ insert a s, u i • v i‖ ≤ ‖w + ∑ i ∈ insert a s, τ i • v i‖ := by
        intro c hc hbetter
        refine ⟨Function.update σ a c, ?_, ?_⟩
        · intro i hi
          rcases Finset.mem_insert.1 hi with rfl | hi
          · rw [Function.update_self]; exact hc
          · have hne : i ≠ a := fun h => ha (h ▸ hi)
            rw [Function.update_of_ne hne]; exact hσ i hi
        · have hsum : ∑ i ∈ insert a s, Function.update σ a c i • v i
              = c • v a + ∑ i ∈ s, σ i • v i := by
            rw [Finset.sum_insert ha, Function.update_self]
            congr 1
            refine Finset.sum_congr rfl fun i hi => ?_
            have hne : i ≠ a := fun h => ha (h ▸ hi)
            rw [Function.update_of_ne hne]
          rw [hsum, Finset.sum_insert ha]
          calc ‖w + (u a • v a + ∑ i ∈ s, u i • v i)‖
              = ‖w + u a • v a + ∑ i ∈ s, u i • v i‖ := by rw [add_assoc]
            _ ≤ ‖w + u a • v a + ∑ i ∈ s, σ i • v i‖ := hle
            _ = ‖W + u a • v a‖ := by rw [hW]; congr 1; abel
            _ ≤ ‖W + c • v a‖ := hbetter
            _ = ‖w + (c • v a + ∑ i ∈ s, σ i • v i)‖ := by rw [hW]; congr 1; abel
      rcases max_cases ‖W + (1/2 : ℝ) • v a‖ ‖W + (-(1/2) : ℝ) • v a‖ with ⟨hmax, _⟩ | ⟨hmax, _⟩
      · exact key (1/2) (Or.inl rfl) (by rw [← hmax]; exact hstep)
      · exact key (-(1/2)) (Or.inr rfl) (by rw [← hmax]; exact hstep)

/-- `_grid_box_reach` is a reach: the largest corner distance bounds the
distance from the centre to *every* point of the box.

`corners` stands for the `2 ^ dim` sign patterns the implementation loops over,
and the hypothesis only asks that it contains them all. -/
theorem norm_le_corner_sup [Fintype ι] (v : ι → V) (u : ι → ℝ) (hu : ∀ i, |u i| ≤ 1 / 2)
    (corners : Finset (ι → ℝ)) (hne : corners.Nonempty)
    (hcorners : ∀ σ : ι → ℝ, (∀ i, σ i = 1 / 2 ∨ σ i = -(1 / 2)) → σ ∈ corners) :
    ‖∑ i, u i • v i‖ ≤ corners.sup' hne fun σ => ‖∑ i, σ i • v i‖ := by
  obtain ⟨σ, hσ, hle⟩ := exists_corner_bound (Finset.univ : Finset ι) v u
    (fun i _ => hu i) 0
  simp only [zero_add] at hle
  exact le_trans hle
    (Finset.le_sup' (fun σ => ‖∑ i, σ i • v i‖) (hcorners σ fun i => hσ i (Finset.mem_univ i)))

omit [DecidableEq ι] in
/-- The `2 ^ dim` children of a box cover it.

A box of half-widths `s i / 2` about its centre splits into the boxes of
half-widths `s i / 4` about the `2 ^ dim` points `± s i / 4`, and this says every
point of the parent lies in one of them: the sign of each coordinate picks the
child.  So refining a box loses no part of the region, and the children have
half the reach of the parent. -/
theorem mem_subdivision (t s : ι → ℝ) (ht : ∀ i, |t i| ≤ s i / 2) :
    ∃ σ : ι → ℝ, (∀ i, σ i = s i / 4 ∨ σ i = -(s i / 4)) ∧ ∀ i, |t i - σ i| ≤ s i / 4 := by
  classical
  refine ⟨fun i => if 0 ≤ t i then s i / 4 else -(s i / 4), fun i => ?_, fun i => ?_⟩
  · by_cases h : 0 ≤ t i <;> simp [h]
  · obtain ⟨h1, h2⟩ := abs_le.1 (ht i)
    by_cases h : 0 ≤ t i
    · simp only [h, if_true]
      rw [abs_le]; constructor <;> linarith
    · push_neg at h
      simp only [h.not_ge, if_false]
      rw [abs_le]; constructor <;> linarith

end Corners

section BranchAndBound

variable {V : Type*} [PseudoMetricSpace V] {ι : Type*} [DecidableEq ι]

/-- The sweep reports a genuine upper bound over the whole region.

`live` are the boxes still under consideration and `pruned` the ones dropped in
this or an earlier round; together they cover the region (`hcov`).  A pruned box
was dropped because its own bound `f (c i) + r i` did not beat the largest value
seen at the time, and `best` is the largest value seen since, so `hpruned` holds
for every one of them.  The reported number `bound` is at least `best` and at
least the bound of every live box.  Then nothing in the region exceeds it.

Nothing here asks that the sweep has converged, so the conclusion holds however
early it stops -- which is what lets `_branch_and_bound_maximum` stop on a probe
budget. -/
theorem branch_and_bound_sound (f : V → ℝ) (R : Set V) (c : ι → V) (r : ι → ℝ)
    (live pruned : Finset ι)
    (hbox : ∀ i, ∀ x : V, dist x (c i) ≤ r i → f x ≤ f (c i) + r i)
    (hcov : ∀ x ∈ R, ∃ i ∈ live ∪ pruned, dist x (c i) ≤ r i)
    {best bound : ℝ} (hbest : best ≤ bound)
    (hpruned : ∀ i ∈ pruned, f (c i) + r i ≤ best)
    (hlive : ∀ i ∈ live, f (c i) + r i ≤ bound) :
    ∀ x ∈ R, f x ≤ bound := by
  classical
  intro x hx
  obtain ⟨i, hi, hdist⟩ := hcov x hx
  refine le_trans (hbox i x hdist) ?_
  rcases Finset.mem_union.1 hi with hi | hi
  · exact hlive i hi
  · exact le_trans (hpruned i hi) hbest

end BranchAndBound

end Cellstine
