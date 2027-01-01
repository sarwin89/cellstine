import Mathlib

/-!
# Which points an interstitial atom can sit at (`core/voids.py`)

`find_void_sites` reports the points where the distance to the nearest atom is
stationary, and labels each one a *maximum* or a *saddle*.  The label is decided
from the directions to the atoms that lie on the empty sphere, and this file
proves that the rule it uses is the right one.

Write `d` for the distance to the nearest atom, `x` for a candidate centre, `r`
for the radius of its sphere, and `D` for the set of vectors from `x` to the
atoms it touches.

* `Cellstine.exists_escape_iff_origin_notMem_convexHull` -- some direction moves
  away from every contact at once exactly when the origin is *outside* the
  convex hull of `D`.  This is the test the classifier runs.
* `Cellstine.exists_pos_infDist_lt` -- when such a direction exists the sphere
  really does grow: a short step along it strictly increases the distance to
  every atom.  Such a centre is not a site, and the search is right to drop it.
* `Cellstine.dist_sq_le_of_origin_mem_convexHull` -- when the origin lies in the
  hull no direction gains anything at first order: some contact stays within
  `√(r² + t²‖v‖²)` of the moved point, so the sphere can only grow quadratically.
  The centre is a critical point.
* `Cellstine.infDist_lt_of_origin_mem_interior` -- when the origin is interior to
  the hull the centre is a strict local maximum, with an explicit radius: every
  move of length less than the inradius of the hull strictly shrinks the sphere.

The three cases -- outside, on the boundary, interior -- are exactly the three
verdicts `_classify_contact_directions` returns.

The last section carries the case that made the distinction necessary.  In a
body-centred cubic metal the octahedral site is the midpoint of two
second-neighbour atoms; only those two touch its sphere, so the origin sits on
the *boundary* of the hull of the contact directions.

* `Cellstine.bcc_infDist_octahedral` -- its empty sphere has radius `a / 2`;
* `Cellstine.bcc_octahedral_contacts` -- exactly two atoms touch it, and they lie
  opposite one another;
* `Cellstine.bcc_octahedral_origin_mem_convexHull` -- so the origin is in the hull
  of the contact directions and the site is a critical point;
* `Cellstine.bcc_infDist_lt_octahedral_shift` -- and indeed the sphere grows when
  the centre slides sideways, which is why a search for Voronoi vertices alone
  cannot see this site;
* `Cellstine.bcc_infDist_tetrahedral` -- while the tetrahedral site, the widest
  hole of the structure, has radius `a √5 / 4`, wider than the octahedral one
  (`Cellstine.bcc_octahedral_lt_tetrahedral`).

Carbon in ferrite sits at the octahedral site, so the saddles are not a
curiosity: without them the defect workflow cannot build the structure.
-/

namespace Cellstine

open Finset Metric RealInnerProductSpace

section Criterion

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- **The escape test.**  A direction that moves away from every contact at once
exists exactly when the origin lies outside the convex hull of the contact
directions.  Moving along `v` increases the distance to a contact in direction
`u` exactly when `⟪v, u⟫ < 0`, so this is the criterion that separates a centre
the sphere can grow away from -- no site at all -- from a critical point. -/
theorem exists_escape_iff_origin_notMem_convexHull [FiniteDimensional ℝ V]
    (s : Finset V) :
    (∃ v : V, ∀ u ∈ s, ⟪v, u⟫ < 0) ↔ (0 : V) ∉ convexHull ℝ (s : Set V) := by
  constructor
  · rintro ⟨v, hv⟩ h0
    rw [Finset.convexHull_eq] at h0
    obtain ⟨w, hw₀, hw₁, hw⟩ := h0
    have hzero : ∑ y ∈ s, w y • y = (0 : V) := by
      rw [Finset.centerMass, hw₁] at hw
      simpa using hw
    have hsum : ∑ y ∈ s, w y * ⟪v, y⟫ = 0 := by
      have hinner : ⟪v, ∑ y ∈ s, w y • y⟫ = ∑ y ∈ s, w y * ⟪v, y⟫ := by
        rw [inner_sum]
        simp [real_inner_smul_right]
      rw [hzero] at hinner
      simpa using hinner.symm
    obtain ⟨y, hy, hwy⟩ : ∃ y ∈ s, 0 < w y := by
      by_contra hcon
      push_neg at hcon
      have : ∑ y ∈ s, w y ≤ 0 := Finset.sum_nonpos (fun y hy => hcon y hy)
      rw [hw₁] at this; linarith
    have hneg : ∑ y ∈ s, w y * ⟪v, y⟫ < 0 := by
      have hlt : ∑ y ∈ s, w y * ⟪v, y⟫ < ∑ _y ∈ s, (0 : ℝ) := by
        refine Finset.sum_lt_sum (fun i hi => ?_) ⟨y, hy, ?_⟩
        · exact mul_nonpos_of_nonneg_of_nonpos (hw₀ i hi) (le_of_lt (hv i hi))
        · exact mul_neg_of_pos_of_neg hwy (hv y hy)
      simpa using hlt
    linarith
  · intro h0
    obtain ⟨f, u, hlt, hu⟩ :=
      geometric_hahn_banach_closed_point (convex_convexHull ℝ (s : Set V))
        (s.finite_toSet.isCompact_convexHull).isClosed h0
    refine ⟨(InnerProductSpace.toDual ℝ V).symm f, fun y hy => ?_⟩
    have hy' := hlt y (subset_convexHull ℝ _ hy)
    have hf0 : f 0 = 0 := map_zero f
    rw [InnerProductSpace.toDual_symm_apply]
    rw [hf0] at hu
    linarith

/-- **A centre with an escape direction is not a site.**  If every atom is at
least `r` away and some direction `v` moves away from all the atoms that are
exactly `r` away, then a short step along `v` puts every atom strictly further
than `r`: the empty sphere grows, so the centre was not stationary. -/
theorem exists_pos_infDist_lt {s : Finset V} {x v : V} {r : ℝ} (hv : v ≠ 0)
    (hr : ∀ a ∈ s, r ≤ dist x a)
    (hescape : ∀ a ∈ s, dist x a = r → ⟪v, a - x⟫ < 0) :
    ∃ t : ℝ, 0 < t ∧ ∀ a ∈ s, r < dist (x + t • v) a := by
  classical
  have hvpos : 0 < ‖v‖ := norm_pos_iff.mpr hv
  set s₂ := s.filter (fun a => dist x a ≠ r) with hs₂
  -- The atoms that are not on the sphere are a positive distance beyond it, and
  -- there are finitely many, so one step length clears them all at once.
  obtain ⟨δ, hδpos, hδ⟩ : ∃ δ : ℝ, 0 < δ ∧ ∀ a ∈ s₂, r + δ ≤ dist x a := by
    rcases s₂.eq_empty_or_nonempty with h | h
    · exact ⟨1, one_pos, fun a ha => by simp [h] at ha⟩
    · obtain ⟨b, hb, hbmin⟩ := s₂.exists_min_image (fun a => dist x a) h
      have hb' : b ∈ s ∧ dist x b ≠ r := by simpa [hs₂] using hb
      have hlt : r < dist x b := lt_of_le_of_ne (hr b hb'.1) (Ne.symm hb'.2)
      refine ⟨dist x b - r, by linarith, fun a ha => ?_⟩
      have := hbmin a ha
      linarith
  refine ⟨δ / (2 * ‖v‖), by positivity, fun a ha => ?_⟩
  set t : ℝ := δ / (2 * ‖v‖) with ht
  have htpos : 0 < t := by positivity
  have htv : t * ‖v‖ = δ / 2 := by rw [ht]; field_simp
  by_cases hcontact : dist x a = r
  · -- On the sphere the step moves away from the atom, so the distance grows.
    have hinner : ⟪v, a - x⟫ < 0 := hescape a ha hcontact
    have hrn : 0 ≤ r := hcontact ▸ dist_nonneg
    have hsq : r ^ 2 < dist (x + t • v) a ^ 2 := by
      have hxa : dist (x + t • v) a = ‖(x - a) + t • v‖ := by
        rw [dist_eq_norm]; congr 1; abel
      rw [hxa, norm_add_sq_real]
      have h1 : ‖x - a‖ = r := by rw [← dist_eq_norm]; exact hcontact
      have h2 : ⟪x - a, t • v⟫ = t * ⟪v, x - a⟫ := by
        rw [real_inner_smul_right, real_inner_comm]
      have h3 : (0 : ℝ) < ⟪v, x - a⟫ := by
        have hflip : ⟪v, x - a⟫ = -⟪v, a - x⟫ := by
          rw [← inner_neg_right]; congr 1; abel
        rw [hflip]; linarith
      have h4 : (0 : ℝ) < ‖t • v‖ ^ 2 := by
        have hn : ‖t • v‖ = t * ‖v‖ := by
          rw [norm_smul, Real.norm_eq_abs, abs_of_pos htpos]
        rw [hn]; positivity
      rw [h1, h2]
      nlinarith [mul_pos htpos h3]
    exact lt_of_pow_lt_pow_left₀ 2 dist_nonneg hsq
  · -- Off the sphere the step is too short to reach the atom.
    have ha₂ : a ∈ s₂ := by simp [hs₂, ha, hcontact]
    have hle := hδ a ha₂
    have hstep : dist x a - dist (x + t • v) a ≤ ‖t • v‖ := by
      have habs := abs_dist_sub_le x (x + t • v) a
      have h' : dist x (x + t • v) = ‖t • v‖ := by
        rw [dist_eq_norm]; simp [norm_neg]
      calc dist x a - dist (x + t • v) a ≤ |dist x a - dist (x + t • v) a| := le_abs_self _
        _ ≤ dist x (x + t • v) := habs
        _ = ‖t • v‖ := h'
    have hnorm : ‖t • v‖ = δ / 2 := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos htpos, htv]
    rw [hnorm] at hstep
    linarith

/-- **A critical point gains nothing at first order.**  If the origin lies in the
convex hull of the directions to the touching atoms then, whichever direction
`v` the centre moves in, one of those atoms stays within `√(r² + t²‖v‖²)`: the
sphere can grow at most quadratically, never linearly. -/
theorem dist_sq_le_of_origin_mem_convexHull [FiniteDimensional ℝ V] {c : Finset V}
    {x : V} {r : ℝ}
    (hc : ∀ a ∈ c, dist x a = r)
    (hhull : (0 : V) ∈ convexHull ℝ ((fun a => a - x) '' (c : Set V)))
    (v : V) (t : ℝ) (ht : 0 ≤ t) :
    ∃ a ∈ c, dist (x + t • v) a ^ 2 ≤ r ^ 2 + t ^ 2 * ‖v‖ ^ 2 := by
  classical
  obtain ⟨a, ha, hinner⟩ : ∃ a ∈ c, 0 ≤ ⟪v, a - x⟫ := by
    by_contra hcon
    push_neg at hcon
    have hnot : (0 : V) ∉ convexHull ℝ ((c.image (fun a => a - x) : Finset V) : Set V) := by
      refine (exists_escape_iff_origin_notMem_convexHull _).mp ⟨v, ?_⟩
      intro u hu
      simp only [Finset.mem_image] at hu
      obtain ⟨a, ha, rfl⟩ := hu
      exact hcon a ha
    rw [Finset.coe_image] at hnot
    exact hnot hhull
  refine ⟨a, ha, ?_⟩
  have hxa : dist (x + t • v) a = ‖(x - a) + t • v‖ := by
    rw [dist_eq_norm]; congr 1; abel
  rw [hxa, norm_add_sq_real]
  have h1 : ‖x - a‖ = r := by rw [← dist_eq_norm]; exact hc a ha
  have h2 : ⟪x - a, t • v⟫ = -(t * ⟪v, a - x⟫) := by
    rw [real_inner_smul_right, real_inner_comm]
    have hflip : ⟪v, x - a⟫ = -⟪v, a - x⟫ := by rw [← inner_neg_right]; congr 1; abel
    rw [hflip]; ring
  have h3 : ‖t • v‖ ^ 2 = t ^ 2 * ‖v‖ ^ 2 := by
    rw [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  rw [h1, h2, h3]
  nlinarith [mul_nonneg ht hinner]

/-- **A centre the contacts surround is a strict local maximum.**  If a ball of
radius `c` around the origin fits inside the convex hull of the contact
directions then every move shorter than `c` strictly shrinks the sphere: the
distance to the nearest atom drops below `r`.  This is the `maximum` verdict,
and the bound is explicit. -/
theorem infDist_lt_of_origin_mem_interior {s : Finset V} {x : V} {r c : ℝ}
    (hc : 0 < c) (hr : 0 ≤ r)
    (hcontact : ∀ a ∈ s, dist x a = r)
    (hball : Metric.ball (0 : V) c ⊆ convexHull ℝ ((fun a => a - x) '' (s : Set V)))
    {v : V} (hv : ‖v‖ = 1) {t : ℝ} (ht : 0 < t) (htc : t < c) :
    ∃ a ∈ s, dist (x + t • v) a < r := by
  classical
  -- The half-radius step along `v` lies in the ball, hence in the hull.
  have hmem : (c / 2) • v ∈ Metric.ball (0 : V) c := by
    simp only [Metric.mem_ball, dist_zero_right, norm_smul, Real.norm_eq_abs, hv,
      abs_of_pos (by positivity : (0 : ℝ) < c / 2), mul_one]
    linarith
  have hhull := hball hmem
  rw [← Finset.coe_image, Finset.convexHull_eq] at hhull
  obtain ⟨w, hw₀, hw₁, hw⟩ := hhull
  set d := s.image (fun a => a - x) with hd
  have hzero : ∑ y ∈ d, w y • y = (c / 2) • v := by
    rw [Finset.centerMass, hw₁] at hw
    simpa using hw
  have hsum : ∑ y ∈ d, w y * ⟪v, y⟫ = c / 2 := by
    have hinner : ⟪v, ∑ y ∈ d, w y • y⟫ = ∑ y ∈ d, w y * ⟪v, y⟫ := by
      rw [inner_sum]; simp [real_inner_smul_right]
    rw [hzero, real_inner_smul_right, real_inner_self_eq_norm_sq, hv] at hinner
    simp at hinner
    linarith [hinner]
  -- So one contact direction has a component of at least `c / 2` along `v`:
  -- the hull reaches at least as far as the ball in every direction.
  obtain ⟨y, hy, hylarge⟩ : ∃ y ∈ d, c / 2 ≤ ⟪v, y⟫ := by
    by_contra hcon
    push_neg at hcon
    obtain ⟨y₀, hy₀, hpos⟩ : ∃ y ∈ d, 0 < w y := by
      by_contra hcon'
      push_neg at hcon'
      have : ∑ y ∈ d, w y ≤ 0 := Finset.sum_nonpos (fun y hy => hcon' y hy)
      rw [hw₁] at this; linarith
    have hlt : ∑ y ∈ d, w y * ⟪v, y⟫ < ∑ y ∈ d, w y * (c / 2) := by
      refine Finset.sum_lt_sum (fun i hi => ?_) ⟨y₀, hy₀, ?_⟩
      · exact mul_le_mul_of_nonneg_left (le_of_lt (hcon i hi)) (hw₀ i hi)
      · exact mul_lt_mul_of_pos_left (hcon y₀ hy₀) hpos
    rw [← Finset.sum_mul, hw₁, one_mul] at hlt
    linarith [hsum]
  obtain ⟨a, ha, rfl⟩ : ∃ a ∈ s, a - x = y := by
    simpa [hd, eq_comm] using hy
  refine ⟨a, ha, ?_⟩
  have hsq : dist (x + t • v) a ^ 2 < r ^ 2 := by
    have hxa : dist (x + t • v) a = ‖(x - a) + t • v‖ := by
      rw [dist_eq_norm]; congr 1; abel
    rw [hxa, norm_add_sq_real]
    have h1 : ‖x - a‖ = r := by rw [← dist_eq_norm]; exact hcontact a ha
    have h2 : ⟪x - a, t • v⟫ = -(t * ⟪v, a - x⟫) := by
      rw [real_inner_smul_right, real_inner_comm]
      have hflip : ⟪v, x - a⟫ = -⟪v, a - x⟫ := by rw [← inner_neg_right]; congr 1; abel
      rw [hflip]; ring
    have h3 : ‖t • v‖ ^ 2 = t ^ 2 := by
      rw [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, hv]; ring
    rw [h1, h2, h3]
    nlinarith [hylarge, ht, htc]
  exact lt_of_pow_lt_pow_left₀ 2 hr hsq

end Criterion

section BodyCentredCubic

/-- Three-dimensional Euclidean space, the setting for the crystal below. -/
abbrev E3 := EuclideanSpace ℝ (Fin 3)

/-- The points of a body-centred cubic lattice of cube edge `a`: the corners of
the cubes and their centres. -/
def bccPoints (a : ℝ) : Set E3 :=
  {p | ∃ n : Fin 3 → ℤ, ∀ i, p i = a * n i} ∪
    {p | ∃ n : Fin 3 → ℤ, ∀ i, p i = a * (n i + 1 / 2)}

/-- The octahedral site of the body-centred cubic lattice: the midpoint of two
atoms a cube edge apart. -/
noncomputable def bccOctahedral (a : ℝ) : E3 := !₂[a / 2, 0, 0]

/-- The tetrahedral site of the body-centred cubic lattice, its widest hole. -/
noncomputable def bccTetrahedral (a : ℝ) : E3 := !₂[a / 2, a / 4, 0]

/-- The octahedral site slid sideways by `t`. -/
noncomputable def bccOctahedralShift (a t : ℝ) : E3 := !₂[a / 2, t, 0]

private lemma dist_sq_three (x p : E3) :
    dist x p ^ 2 = (x 0 - p 0) ^ 2 + (x 1 - p 1) ^ 2 + (x 2 - p 2) ^ 2 := by
  rw [EuclideanSpace.dist_eq, Real.sq_sqrt (by positivity)]
  simp [Fin.sum_univ_three, Real.dist_eq, sq_abs]

private lemma eq_of_sq_eq {d r : ℝ} (hd : 0 ≤ d) (hr : 0 ≤ r) (h : d ^ 2 = r ^ 2) : d = r := by
  nlinarith

private lemma le_of_sq_le {d r : ℝ} (hd : 0 ≤ d) (h : r ^ 2 ≤ d ^ 2) : r ≤ d := by nlinarith

/-- A lattice coordinate is never nearer than half a cube edge to a half-integer
plane. -/
private lemma half_sq (n : ℤ) : (1 : ℝ) / 4 ≤ ((n : ℝ) + 1 / 2) ^ 2 := by
  rcases (by omega : n ≤ -1 ∨ 0 ≤ n) with h | h
  · have : (n : ℝ) ≤ -1 := by exact_mod_cast h
    nlinarith
  · have : (0 : ℝ) ≤ (n : ℝ) := by exact_mod_cast h
    nlinarith

private lemma half_sq' (n : ℤ) : (1 : ℝ) / 4 ≤ (1 / 2 - (n : ℝ)) ^ 2 := by
  have := half_sq (-n); push_cast at this; nlinarith

/-- The same bound at a quarter-integer plane. -/
private lemma quarter_sq (n : ℤ) : (1 : ℝ) / 16 ≤ ((n : ℝ) + 1 / 4) ^ 2 := by
  rcases (by omega : n ≤ -1 ∨ 0 ≤ n) with h | h
  · have : (n : ℝ) ≤ -1 := by exact_mod_cast h
    nlinarith
  · have : (0 : ℝ) ≤ (n : ℝ) := by exact_mod_cast h
    nlinarith

private lemma quarter_sq' (n : ℤ) : (1 : ℝ) / 16 ≤ (1 / 4 - (n : ℝ)) ^ 2 := by
  have := quarter_sq (-n); push_cast at this; nlinarith

private lemma zero_mem_bccPoints (a : ℝ) : (0 : E3) ∈ bccPoints a :=
  Or.inl ⟨fun _ => 0, by intro i; simp⟩

private lemma bcc_infDist_eq {a r : ℝ} {x : E3} (hlb : ∀ p ∈ bccPoints a, r ≤ dist x p)
    {p₀ : E3} (hp₀ : p₀ ∈ bccPoints a) (hd : dist x p₀ = r) :
    Metric.infDist x (bccPoints a) = r :=
  le_antisymm (hd ▸ Metric.infDist_le_dist_of_mem hp₀)
    ((Metric.le_infDist ⟨p₀, hp₀⟩).mpr hlb)

/-- Sliding sideways by `t` keeps every corner column at least `min t (a/2 - t)`
away in that coordinate. -/
private lemma shift_corner {a t m : ℝ} (ha : 0 < a) (hm0 : 0 < m) (hmt : m ≤ t)
    (hma : m ≤ a / 2 - t) (n : ℤ) : m ^ 2 ≤ (t - a * n) ^ 2 := by
  rcases (by omega : n ≤ -1 ∨ n = 0 ∨ 1 ≤ n) with h | h | h
  · have hn : (n : ℝ) ≤ -1 := by exact_mod_cast h
    have h1 : m ≤ t - a * n := by nlinarith [mul_nonneg ha.le (by linarith : (0:ℝ) ≤ -1 - (n:ℝ))]
    nlinarith
  · subst h; simp; nlinarith
  · have hn : (1 : ℝ) ≤ (n : ℝ) := by exact_mod_cast h
    have h1 : m ≤ a * n - t := by nlinarith [mul_nonneg ha.le (by linarith : (0:ℝ) ≤ (n:ℝ) - 1)]
    nlinarith

/-- The same for the body-centre columns. -/
private lemma shift_centre {a t m : ℝ} (ha : 0 < a) (hm0 : 0 < m) (hmt : m ≤ t)
    (hma : m ≤ a / 2 - t) (n : ℤ) : m ^ 2 ≤ (t - a * ((n : ℝ) + 1 / 2)) ^ 2 := by
  rcases (by omega : n ≤ -1 ∨ n = 0 ∨ 1 ≤ n) with h | h | h
  · have hn : (n : ℝ) ≤ -1 := by exact_mod_cast h
    have h1 : m ≤ t - a * ((n : ℝ) + 1 / 2) := by
      nlinarith [mul_nonneg ha.le (by linarith : (0:ℝ) ≤ -1 - (n:ℝ))]
    nlinarith
  · subst h; push_cast; nlinarith
  · have hn : (1 : ℝ) ≤ (n : ℝ) := by exact_mod_cast h
    have h1 : m ≤ a * ((n : ℝ) + 1 / 2) - t := by
      nlinarith [mul_nonneg ha.le (by linarith : (0:ℝ) ≤ (n:ℝ) - 1)]
    nlinarith

/-- The empty sphere at the octahedral site has radius `a / 2`. -/
theorem bcc_infDist_octahedral {a : ℝ} (ha : 0 < a) :
    Metric.infDist (bccOctahedral a) (bccPoints a) = a / 2 := by
  have hx0 : bccOctahedral a 0 = a / 2 := by simp [bccOctahedral]
  have hx1 : bccOctahedral a 1 = 0 := by simp [bccOctahedral]
  have hx2 : bccOctahedral a 2 = 0 := by simp [bccOctahedral]
  refine bcc_infDist_eq (fun p hp => ?_) (zero_mem_bccPoints a) ?_
  · refine le_of_sq_le dist_nonneg ?_
    rw [dist_sq_three, hx0, hx1, hx2]
    rcases hp with ⟨n, hn⟩ | ⟨n, hn⟩
    · rw [hn 0, hn 1, hn 2]
      nlinarith [mul_le_mul_of_nonneg_left (half_sq' (n 0)) (sq_nonneg a),
        mul_nonneg (sq_nonneg a) (sq_nonneg ((n 1 : ℝ))),
        mul_nonneg (sq_nonneg a) (sq_nonneg ((n 2 : ℝ)))]
    · rw [hn 0, hn 1, hn 2]
      nlinarith [mul_le_mul_of_nonneg_left (half_sq (n 1)) (sq_nonneg a),
        mul_le_mul_of_nonneg_left (half_sq (n 2)) (sq_nonneg a),
        mul_nonneg (sq_nonneg a) (sq_nonneg ((n 0 : ℝ)))]
  · refine eq_of_sq_eq dist_nonneg (by positivity) ?_
    rw [dist_sq_three, hx0, hx1, hx2]
    simp

/-- Only two atoms touch the octahedral sphere, and they lie opposite one
another: the two cube corners the site sits between. -/
theorem bcc_octahedral_contacts {a : ℝ} (ha : 0 < a) :
    {p ∈ bccPoints a | dist (bccOctahedral a) p = a / 2} = {(0 : E3), !₂[a, 0, 0]} := by
  have ha2 : (0 : ℝ) < a ^ 2 := by positivity
  have hx0 : bccOctahedral a 0 = a / 2 := by simp [bccOctahedral]
  have hx1 : bccOctahedral a 1 = 0 := by simp [bccOctahedral]
  have hx2 : bccOctahedral a 2 = 0 := by simp [bccOctahedral]
  ext p
  simp only [Set.mem_setOf_eq, Set.mem_insert_iff, Set.mem_singleton_iff]
  constructor
  · rintro ⟨hp, hd⟩
    have hsq : dist (bccOctahedral a) p ^ 2 = (a / 2) ^ 2 := by rw [hd]
    rw [dist_sq_three, hx0, hx1, hx2] at hsq
    rcases hp with ⟨n, hn⟩ | ⟨n, hn⟩
    · -- A corner: the two transverse coordinates must vanish and the first is
      -- one of the two corners the site lies between.
      rw [hn 0, hn 1, hn 2] at hsq
      have h0 := mul_le_mul_of_nonneg_left (half_sq' (n 0)) (sq_nonneg a)
      have h1 : (0 : ℝ) ≤ a ^ 2 * ((n 1 : ℝ)) ^ 2 := by positivity
      have h2 : (0 : ℝ) ≤ a ^ 2 * ((n 2 : ℝ)) ^ 2 := by positivity
      have hn1 : (n 1 : ℝ) = 0 := by
        have hle : a ^ 2 * ((n 1 : ℝ)) ^ 2 ≤ a ^ 2 * 0 := by nlinarith
        exact (pow_eq_zero_iff two_ne_zero).mp
          (le_antisymm (le_of_mul_le_mul_left hle ha2) (sq_nonneg _))
      have hn2 : (n 2 : ℝ) = 0 := by
        have hle : a ^ 2 * ((n 2 : ℝ)) ^ 2 ≤ a ^ 2 * 0 := by nlinarith
        exact (pow_eq_zero_iff two_ne_zero).mp
          (le_antisymm (le_of_mul_le_mul_left hle ha2) (sq_nonneg _))
      have hz : (n 0 : ℝ) * ((n 0 : ℝ) - 1) = 0 := by
        have hprod : a ^ 2 * ((n 0 : ℝ) * ((n 0 : ℝ) - 1)) = 0 := by nlinarith
        rcases mul_eq_zero.mp hprod with h | h
        · exact absurd h (ne_of_gt ha2)
        · exact h
      rcases mul_eq_zero.mp hz with h | h
      · left
        ext i; fin_cases i <;> simp [hn, h, hn1, hn2]
      · right
        have h' : (n 0 : ℝ) = 1 := by linarith
        ext i; fin_cases i <;> simp [hn, h', hn1, hn2]
    · -- A body centre is `a / √2` away at the closest, too far to touch.
      exfalso
      rw [hn 0, hn 1, hn 2] at hsq
      have h1 := mul_le_mul_of_nonneg_left (half_sq (n 1)) (sq_nonneg a)
      have h2 := mul_le_mul_of_nonneg_left (half_sq (n 2)) (sq_nonneg a)
      have h0 : (0 : ℝ) ≤ a ^ 2 * ((n 0 : ℝ)) ^ 2 := by positivity
      nlinarith
  · intro h
    rcases h with rfl | rfl
    · refine ⟨zero_mem_bccPoints a, ?_⟩
      refine eq_of_sq_eq dist_nonneg (by positivity) ?_
      rw [dist_sq_three, hx0, hx1, hx2]; simp
    · refine ⟨Or.inl ⟨fun i => if i = 0 then 1 else 0, ?_⟩, ?_⟩
      · intro i; fin_cases i <;> simp
      · refine eq_of_sq_eq dist_nonneg (by positivity) ?_
        rw [dist_sq_three, hx0, hx1, hx2]
        simp
        ring

/-- The two contacts are antipodal, so the origin lies in the convex hull of the
contact directions: by `dist_sq_le_of_origin_mem_convexHull` the octahedral site
is a critical point of the distance function.  It is on the *boundary* of that
hull, which is why the next lemma can still make the sphere grow. -/
theorem bcc_octahedral_origin_mem_convexHull {a : ℝ} (ha : 0 < a) :
    (0 : E3) ∈ convexHull ℝ ((fun p => p - bccOctahedral a) ''
      {p ∈ bccPoints a | dist (bccOctahedral a) p = a / 2}) := by
  rw [bcc_octahedral_contacts ha, Set.image_insert_eq, Set.image_singleton]
  have h1 : (0 : E3) - bccOctahedral a = -bccOctahedral a := by module
  have h2 : (!₂[a, 0, 0] : E3) - bccOctahedral a = bccOctahedral a := by
    ext i; fin_cases i <;> simp [bccOctahedral, sub_eq_iff_eq_add]
  rw [h1, h2, convexHull_pair]
  exact ⟨1 / 2, 1 / 2, by norm_num, by norm_num, by norm_num, by module⟩

/-- The octahedral sphere grows when its centre slides sideways, which is what
makes the site a saddle rather than a vertex of the Voronoi diagram. -/
theorem bcc_infDist_lt_octahedral_shift {a t : ℝ} (ha : 0 < a) (ht : 0 < t) (hta : t < a / 2) :
    a / 2 < Metric.infDist (bccOctahedralShift a t) (bccPoints a) := by
  set m : ℝ := min t (a / 2 - t) with hm
  have hmt : m ≤ t := min_le_left _ _
  have hma : m ≤ a / 2 - t := min_le_right _ _
  have hm0 : 0 < m := lt_min ht (by linarith)
  have hx0 : bccOctahedralShift a t 0 = a / 2 := by simp [bccOctahedralShift]
  have hx1 : bccOctahedralShift a t 1 = t := by simp [bccOctahedralShift]
  have hx2 : bccOctahedralShift a t 2 = 0 := by simp [bccOctahedralShift]
  have hkey : ∀ p ∈ bccPoints a,
      Real.sqrt (a ^ 2 / 4 + m ^ 2) ≤ dist (bccOctahedralShift a t) p := by
    intro p hp
    refine le_of_sq_le dist_nonneg ?_
    rw [Real.sq_sqrt (by positivity), dist_sq_three, hx0, hx1, hx2]
    rcases hp with ⟨n, hn⟩ | ⟨n, hn⟩
    · rw [hn 0, hn 1, hn 2]
      nlinarith [mul_le_mul_of_nonneg_left (half_sq' (n 0)) (sq_nonneg a),
        shift_corner ha hm0 hmt hma (n 1), sq_nonneg (0 - a * (n 2 : ℝ))]
    · rw [hn 0, hn 1, hn 2]
      nlinarith [mul_le_mul_of_nonneg_left (half_sq (n 2)) (sq_nonneg a),
        shift_centre ha hm0 hmt hma (n 1), sq_nonneg (a / 2 - a * ((n 0 : ℝ) + 1 / 2))]
  have hlt : a / 2 < Real.sqrt (a ^ 2 / 4 + m ^ 2) := by
    rw [Real.lt_sqrt (by positivity)]
    nlinarith
  exact lt_of_lt_of_le hlt ((Metric.le_infDist ⟨0, zero_mem_bccPoints a⟩).mpr hkey)

/-- The empty sphere at the tetrahedral site has radius `a √5 / 4`. -/
theorem bcc_infDist_tetrahedral {a : ℝ} (ha : 0 < a) :
    Metric.infDist (bccTetrahedral a) (bccPoints a) = a * Real.sqrt 5 / 4 := by
  have h5 : (a * Real.sqrt 5 / 4) ^ 2 = 5 * a ^ 2 / 16 := by
    rw [div_pow, mul_pow, Real.sq_sqrt (by norm_num)]; ring
  have hx0 : bccTetrahedral a 0 = a / 2 := by simp [bccTetrahedral]
  have hx1 : bccTetrahedral a 1 = a / 4 := by simp [bccTetrahedral]
  have hx2 : bccTetrahedral a 2 = 0 := by simp [bccTetrahedral]
  refine le_antisymm ?_ ((Metric.le_infDist ⟨0, zero_mem_bccPoints a⟩).mpr ?_)
  · refine le_trans (Metric.infDist_le_dist_of_mem (zero_mem_bccPoints a)) ?_
    refine le_of_eq (eq_of_sq_eq dist_nonneg (by positivity) ?_)
    rw [dist_sq_three, hx0, hx1, hx2, h5]
    simp
    ring
  · intro p hp
    refine le_of_sq_le dist_nonneg ?_
    rw [h5, dist_sq_three, hx0, hx1, hx2]
    rcases hp with ⟨n, hn⟩ | ⟨n, hn⟩
    · rw [hn 0, hn 1, hn 2]
      nlinarith [mul_le_mul_of_nonneg_left (half_sq' (n 0)) (sq_nonneg a),
        mul_le_mul_of_nonneg_left (quarter_sq' (n 1)) (sq_nonneg a),
        sq_nonneg (0 - a * (n 2 : ℝ))]
    · rw [hn 0, hn 1, hn 2]
      nlinarith [mul_le_mul_of_nonneg_left (quarter_sq (n 1)) (sq_nonneg a),
        mul_le_mul_of_nonneg_left (half_sq (n 2)) (sq_nonneg a),
        sq_nonneg (a / 2 - a * ((n 0 : ℝ) + 1 / 2))]

/-- The tetrahedral hole is the wider of the two: `a √5 / 4 > a / 2`. -/
theorem bcc_octahedral_lt_tetrahedral {a : ℝ} (ha : 0 < a) : a / 2 < a * Real.sqrt 5 / 4 := by
  have h : (2 : ℝ) < Real.sqrt 5 := by
    have h4 : Real.sqrt 4 < Real.sqrt 5 := by
      apply Real.sqrt_lt_sqrt <;> norm_num
    rwa [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)] at h4
  nlinarith

end BodyCentredCubic

end Cellstine
