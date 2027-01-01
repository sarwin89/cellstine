import Mathlib

/-!
# What the site tolerance can and cannot merge

Every structural comparison in the package -- the symmetry search of
`core/symmetry3d.py`, the equivalent-site sweep of `symmetry/`, the coincidence
collapse in the moire builder -- goes through
`core/geometry.PeriodicSiteIndex.match`, which calls two sites *the same* when
their minimum-image separation is at most a tolerance.  That is a
floating-point decision, and the question it raises is not whether the bucket
search is complete (that is
`RequestProject/PeriodicGeometry.lean`) but whether the answer it gives is the
intended one.  This file settles that.

Write `s` for the smallest minimum-image separation between two distinct sites
of a structure and `t` for the tolerance.

* **Below half the separation the tolerance cannot merge anything**
  (`Cellstine.unique_site_of_two_mul_lt`, `Cellstine.eq_of_dist_le_tolerance`).
  If `2 t < s`, at most one site lies within `t` of any point at all, so a match
  is unambiguous and a site matches only itself.

* **A matched isometry permutes the sites**
  (`Cellstine.site_match_injOn`, `Cellstine.site_match_image_eq`).  This is what
  `analyse_symmetry` needs: if a candidate operation moves every site to within
  `t` of some site, and it does not contract distances, then the assignment it
  induces is injective, hence -- the site set being finite -- a permutation.  No
  two sites can be mapped onto one, and none is left unhit.

* **The bound is sharp** (`Cellstine.tolerance_merge_sharp`).  At `2 t = s` two
  distinct sites are both within `t` of the midpoint, so `2 t < s` cannot be
  relaxed to `2 t ≤ s`.

* **Being within tolerance is not transitive**
  (`Cellstine.within_tolerance_not_transitive`).  Three sites spaced `t` apart
  chain into a merge across `2 t`.  This is why the matching must resolve to a
  canonical representative -- the `prefer_lowest` branch of `match` -- rather
  than close the relation transitively, which would collapse a whole chain.

The statements are in a general pseudo-metric space, so they apply verbatim to
the minimum-image distance on the periodic cell, which is a pseudo-metric rather
than a metric.
-/

namespace Cellstine

variable {X : Type*} [PseudoMetricSpace X]

/-- The sites of `S` are at least `s` apart: `s` is a lower bound on the
minimum-image separation of two distinct sites. -/
def Separated (S : Finset X) (s : ℝ) : Prop :=
  ∀ p ∈ S, ∀ q ∈ S, p ≠ q → s ≤ dist p q

/-- **A tolerance below half the site separation cannot merge two sites.**  At
most one site lies within `t` of any point, so a match is never ambiguous. -/
theorem unique_site_of_two_mul_lt {S : Finset X} {s t : ℝ} (hsep : Separated S s)
    (ht : 2 * t < s) {p q₁ q₂ : X} (h1 : q₁ ∈ S) (h2 : q₂ ∈ S)
    (d1 : dist p q₁ ≤ t) (d2 : dist p q₂ ≤ t) : q₁ = q₂ := by
  by_contra hne
  have hs := hsep q₁ h1 q₂ h2 hne
  have htri := dist_triangle q₁ p q₂
  rw [dist_comm q₁ p] at htri
  linarith

/-- Under the same bound a site matches only itself. -/
theorem eq_of_dist_le_tolerance {S : Finset X} {s t : ℝ} (hsep : Separated S s)
    (ht : 2 * t < s) {p q : X} (hp : p ∈ S) (hq : q ∈ S) (d : dist p q ≤ t) : p = q :=
  unique_site_of_two_mul_lt hsep ht hp hq (by simpa using le_trans dist_nonneg d) d

/-- **A matched operation cannot fold two sites into one.**  `f` is the candidate
operation and `m` the site it is matched to; if `f` does not contract distances
between sites -- an isometry in particular -- the assignment is injective. -/
theorem site_match_injOn {S : Finset X} {s t : ℝ} (hsep : Separated S s) (ht : 2 * t < s)
    {f m : X → X} (hf : ∀ p ∈ S, ∀ q ∈ S, dist p q ≤ dist (f p) (f q))
    (hclose : ∀ p ∈ S, dist (f p) (m p) ≤ t) : Set.InjOn m S := by
  intro p hp q hq hmpq
  by_contra hne
  have hs := hsep p hp q hq hne
  have h1 := hclose p hp
  have h2 := hclose q hq
  rw [hmpq] at h1
  have hfd : dist (f p) (f q) ≤ 2 * t := by
    have htri := dist_triangle (f p) (m q) (f q)
    rw [dist_comm (m q) (f q)] at htri
    linarith
  have := hf p hp q hq
  linarith

/-- **A matched operation permutes the sites.**  The site set is finite, so an
injective assignment into it is onto: every site is hit exactly once. -/
theorem site_match_image_eq [DecidableEq X] {S : Finset X} {s t : ℝ} (hsep : Separated S s)
    (ht : 2 * t < s) {f m : X → X} (hf : ∀ p ∈ S, ∀ q ∈ S, dist p q ≤ dist (f p) (f q))
    (hmem : ∀ p ∈ S, m p ∈ S) (hclose : ∀ p ∈ S, dist (f p) (m p) ≤ t) :
    S.image m = S := by
  have hinj := site_match_injOn hsep ht hf hclose
  refine Finset.eq_of_subset_of_card_le (fun x hx => ?_) ?_
  · obtain ⟨p, hp, rfl⟩ := Finset.mem_image.mp hx
    exact hmem p hp
  · rw [Finset.card_image_of_injOn hinj]

/-- **The bound is sharp.**  At exactly twice the tolerance two distinct sites are
both within `t` of the midpoint, so `2 t < s` cannot be weakened to `2 t ≤ s`. -/
theorem tolerance_merge_sharp {t : ℝ} (ht : 0 < t) :
    ∃ p q₁ q₂ : ℝ, q₁ ≠ q₂ ∧ dist q₁ q₂ = 2 * t ∧ dist p q₁ ≤ t ∧ dist p q₂ ≤ t := by
  refine ⟨t, 0, 2 * t, by linarith, ?_, ?_, ?_⟩
  · rw [Real.dist_eq, show (0:ℝ) - 2 * t = -(2 * t) by ring, abs_neg, abs_of_pos (by linarith)]
  · rw [Real.dist_eq, sub_zero, abs_of_pos ht]
  · rw [Real.dist_eq, show t - 2 * t = -t by ring, abs_neg, abs_of_pos ht]

/-- **Being within tolerance is not transitive.**  Three sites spaced `t` apart
chain into a merge across `2 t`, which is why the matching resolves to a
canonical representative instead of closing the relation transitively. -/
theorem within_tolerance_not_transitive {t : ℝ} (ht : 0 < t) :
    ∃ a b c : ℝ, dist a b ≤ t ∧ dist b c ≤ t ∧ ¬ dist a c ≤ t := by
  refine ⟨0, t, 2 * t, ?_, ?_, ?_⟩
  · rw [Real.dist_eq, show (0:ℝ) - t = -t by ring, abs_neg, abs_of_pos ht]
  · rw [Real.dist_eq, show t - 2 * t = -t by ring, abs_neg, abs_of_pos ht]
  · rw [Real.dist_eq, show (0:ℝ) - 2 * t = -(2 * t) by ring, abs_neg, abs_of_pos (by linarith)]
    linarith

end Cellstine
