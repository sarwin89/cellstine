import Mathlib
import RequestProject.ReciprocalMesh

/-!
# Wigner–Seitz cells and the first Brillouin zone

`core/brillouin.py` builds the Wigner–Seitz cell of a lattice — applied to the
reciprocal lattice, the first Brillouin zone — as a convex polytope: it collects
the bisector half spaces of a shell of lattice vectors, throws away the ones
whose midpoint is not in the cell, intersects triples of the survivors to get the
vertices, and reads the faces off them.  `core/kpath.py` then walks rays out of
the origin to the boundary of that polytope.  The statements below are the
mathematics those steps rely on, and `tests/test_brillouin.py` checks the same
facts numerically.

## Main results

* `Cellstine.wignerSeitz_eq_halfSpaces` — the cell, defined as the points no
  further from the origin than from any lattice point, *is* the intersection of
  the bisector half spaces `⟪r, g⟫ ≤ ‖g‖² / 2` that the code intersects, and
  `Cellstine.convex_wignerSeitz`, `Cellstine.neg_mem_wignerSeitz` — it is convex
  and centrosymmetric.
* `Cellstine.inner_le_normSq_of_mem_bisector` — **the pruning rule**: if any
  point of the cell lies on the bisector of `g`, then the midpoint `g / 2` is
  itself in the cell.  Contrapositively, a bisector whose midpoint is cut off by
  another one carries no face, which is exactly the midpoint test the search
  uses to shrink the shell, and `Cellstine.norm_half_le_of_mem_bisector` says the
  same thing as the distance comparison the code writes.
* `Cellstine.mem_wignerSeitz_of_norm_lt_half` — every point closer to the origin
  than half the shortest lattice vector is inside, so the reported inradius is a
  guaranteed clearance.
* `Cellstine.sub_mem_wignerSeitz_of_min` and `Cellstine.norm_eq_of_both_mem` —
  the cell tiles: a nearest lattice point puts any point into the cell, and two
  translates that both land inside are the same distance out.
* `Cellstine.boundaryScale_smul_mem`, `Cellstine.notMem_of_boundaryScale_lt` —
  a ray leaves the polytope exactly once, at the scale
  `min c i / ⟪d, f i⟫` over the faces it runs into, which is what
  `WignerSeitzCell.boundary_scale` returns.
* `Cellstine.det_reciprocalBasis` — the zone has volume `(2π)³ / |det A|`.
-/

namespace Cellstine

open scoped RealInnerProductSpace

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-! ### The cell and its half spaces -/

/-- The Wigner–Seitz cell of a set `L` of lattice vectors: the points at least as
close to the origin as to every lattice point. -/
def wignerSeitz (L : Set V) : Set V := {r | ∀ g ∈ L, ‖r‖ ≤ ‖r - g‖}

/-- The intersection of the bisector half spaces of `L`, which is the description
the polytope search works with. -/
def bisectorHalfSpaces (L : Set V) : Set V := {r | ∀ g ∈ L, 2 * ⟪r, g⟫ ≤ ‖g‖ ^ 2}

theorem norm_le_norm_sub_iff (r g : V) : ‖r‖ ≤ ‖r - g‖ ↔ 2 * ⟪r, g⟫ ≤ ‖g‖ ^ 2 := by
  have hexp : ‖r - g‖ ^ 2 = ‖r‖ ^ 2 - 2 * ⟪r, g⟫ + ‖g‖ ^ 2 := norm_sub_sq_real r g
  constructor
  · intro h
    have hsq : ‖r‖ ^ 2 ≤ ‖r - g‖ ^ 2 := by
      have := mul_self_le_mul_self (norm_nonneg r) h
      simpa [pow_two] using this
    nlinarith [hexp]
  · intro h
    have hsq : ‖r‖ ^ 2 ≤ ‖r - g‖ ^ 2 := by nlinarith [hexp]
    exact (pow_le_pow_iff_left₀ (norm_nonneg r) (norm_nonneg _) two_ne_zero).1 hsq

/-- **The cell is the intersection of the bisector half spaces.**  The two
descriptions of the Wigner–Seitz cell agree, which is why a distance condition
may be tested as a linear inequality. -/
theorem wignerSeitz_eq_halfSpaces (L : Set V) : wignerSeitz L = bisectorHalfSpaces L := by
  ext r
  simp only [wignerSeitz, bisectorHalfSpaces, Set.mem_setOf_eq]
  exact forall₂_congr fun g _ => norm_le_norm_sub_iff r g

/-- The cell is convex: it is an intersection of half spaces. -/
theorem convex_wignerSeitz (L : Set V) : Convex ℝ (wignerSeitz L) := by
  rw [wignerSeitz_eq_halfSpaces]
  intro x hx y hy a b ha hb _hab g hg
  have hx' : 2 * ⟪x, g⟫ ≤ ‖g‖ ^ 2 := hx g hg
  have hy' : 2 * ⟪y, g⟫ ≤ ‖g‖ ^ 2 := hy g hg
  have hsplit : ⟪a • x + b • y, g⟫ = a * ⟪x, g⟫ + b * ⟪y, g⟫ := by
    rw [inner_add_left, real_inner_smul_left, real_inner_smul_left]
  rw [hsplit]
  nlinarith

omit [InnerProductSpace ℝ V] in
/-- The origin is in the cell. -/
theorem zero_mem_wignerSeitz (L : Set V) : (0 : V) ∈ wignerSeitz L := by
  intro g _
  simp

omit [InnerProductSpace ℝ V] in
/-- The cell is centrosymmetric, because the lattice is. -/
theorem neg_mem_wignerSeitz {L : Set V} (hL : ∀ g ∈ L, -g ∈ L) {r : V}
    (hr : r ∈ wignerSeitz L) : -r ∈ wignerSeitz L := by
  intro g hg
  have hnorm : ‖r - -g‖ = ‖-r - g‖ := by
    rw [← norm_neg (r - -g)]
    congr 1
    abel
  calc ‖-r‖ = ‖r‖ := norm_neg r
    _ ≤ ‖r - -g‖ := hr (-g) (hL g hg)
    _ = ‖-r - g‖ := hnorm

/-! ### The midpoint test that prunes the search -/

/-- **A bisector that carries a point of the cell has its midpoint in the cell.**
If some `r` in the cell lies on the bisector of `g` — that is, `r` is as far from
`g` as from the origin — then no lattice point `h` is closer to `g / 2` than the
origin is.  Contrapositively, a lattice vector whose midpoint is cut off by
another bisector carries no face at all, which is the test that shrinks the
search shell. -/
theorem inner_le_normSq_of_mem_bisector {L : Set V} (hsub : ∀ ⦃g h⦄, g ∈ L → h ∈ L → g - h ∈ L)
    {g r : V} (hg : g ∈ L) (hr : r ∈ wignerSeitz L) (hbis : ‖r‖ = ‖r - g‖) :
    ∀ h ∈ L, ⟪g, h⟫ ≤ ‖h‖ ^ 2 := by
  rw [wignerSeitz_eq_halfSpaces] at hr
  intro h hh
  have hgh : g - h ∈ L := hsub hg hh
  have h1 : 2 * ⟪r, h⟫ ≤ ‖h‖ ^ 2 := hr h hh
  have h2 : 2 * ⟪r, g - h⟫ ≤ ‖g - h‖ ^ 2 := hr (g - h) hgh
  have hgeq : 2 * ⟪r, g⟫ = ‖g‖ ^ 2 := by
    have := (norm_le_norm_sub_iff r g).1 (le_of_eq hbis)
    have hge : ‖g‖ ^ 2 ≤ 2 * ⟪r, g⟫ := by
      have hexp : ‖r - g‖ ^ 2 = ‖r‖ ^ 2 - 2 * ⟪r, g⟫ + ‖g‖ ^ 2 := norm_sub_sq_real r g
      have hsq : ‖r‖ ^ 2 = ‖r - g‖ ^ 2 := by rw [hbis]
      linarith
    linarith
  have hexpand : ‖g - h‖ ^ 2 = ‖g‖ ^ 2 - 2 * ⟪g, h⟫ + ‖h‖ ^ 2 := norm_sub_sq_real g h
  have hsplit : ⟪r, g - h⟫ = ⟪r, g⟫ - ⟪r, h⟫ := inner_sub_right _ _ _
  nlinarith [h1, h2, hgeq, hexpand, hsplit]

/-- The same statement as a distance: the midpoint `g / 2` of a bisector that
touches the cell is no further from a lattice point than from the origin. -/
theorem norm_half_le_of_mem_bisector {L : Set V} (hsub : ∀ ⦃g h⦄, g ∈ L → h ∈ L → g - h ∈ L)
    {g r : V} (hg : g ∈ L) (hr : r ∈ wignerSeitz L) (hbis : ‖r‖ = ‖r - g‖) :
    ∀ h ∈ L, ‖(2 : ℝ)⁻¹ • g‖ ≤ ‖(2 : ℝ)⁻¹ • g - h‖ := by
  intro h hh
  have key := inner_le_normSq_of_mem_bisector hsub hg hr hbis h hh
  rw [norm_le_norm_sub_iff]
  have : ⟪(2 : ℝ)⁻¹ • g, h⟫ = 2⁻¹ * ⟪g, h⟫ := real_inner_smul_left _ _ _
  rw [this]
  nlinarith [key, sq_nonneg ‖h‖]

/-! ### The inscribed ball -/

/-- **The inradius is a clearance.**  Every point closer to the origin than half
the shortest nonzero lattice vector is inside the cell. -/
theorem mem_wignerSeitz_of_norm_lt_half {L : Set V} {lam : ℝ}
    (hlam : ∀ g ∈ L, g ≠ 0 → lam ≤ ‖g‖) {r : V} (hr : 2 * ‖r‖ < lam) :
    r ∈ wignerSeitz L := by
  rw [wignerSeitz_eq_halfSpaces]
  intro g hg
  rcases eq_or_ne g 0 with rfl | hne
  · simp
  · have hge : lam ≤ ‖g‖ := hlam g hg hne
    have hcs : ⟪r, g⟫ ≤ ‖r‖ * ‖g‖ := real_inner_le_norm r g
    have hgpos : 0 < ‖g‖ := norm_pos_iff.2 hne
    nlinarith [hcs, hge, hr, hgpos, norm_nonneg r]

/-! ### The cell tiles space -/

omit [InnerProductSpace ℝ V] in
/-- **A nearest lattice point brings a point into the cell.**  This is why the
cell tiles: every point of space has a translate inside it. -/
theorem sub_mem_wignerSeitz_of_min {L : Set V} (hadd : ∀ ⦃g h⦄, g ∈ L → h ∈ L → g + h ∈ L)
    {r g₀ : V} (hg₀ : g₀ ∈ L) (hmin : ∀ g ∈ L, ‖r - g₀‖ ≤ ‖r - g‖) :
    r - g₀ ∈ wignerSeitz L := by
  intro h hh
  have := hmin (g₀ + h) (hadd hg₀ hh)
  simpa [sub_add_eq_sub_sub] using this

omit [InnerProductSpace ℝ V] in
/-- Two translates of one point that both land in the cell are equally far out,
so the tiling overlaps only on the boundary. -/
theorem norm_eq_of_both_mem {L : Set V} (hsub : ∀ ⦃g h⦄, g ∈ L → h ∈ L → g - h ∈ L)
    {r g g' : V} (hg : g ∈ L) (hg' : g' ∈ L) (h1 : r - g ∈ wignerSeitz L)
    (h2 : r - g' ∈ wignerSeitz L) : ‖r - g‖ = ‖r - g'‖ := by
  have hle : ‖r - g‖ ≤ ‖r - g'‖ := by
    have := h1 (g' - g) (hsub hg' hg)
    simpa [sub_sub_sub_cancel_left, sub_sub, add_comm, add_left_comm, add_assoc,
      sub_add_eq_sub_sub] using this
  have hge : ‖r - g'‖ ≤ ‖r - g‖ := by
    have := h2 (g - g') (hsub hg hg')
    simpa [sub_sub_sub_cancel_left, sub_sub, add_comm, add_left_comm, add_assoc,
      sub_add_eq_sub_sub] using this
  exact le_antisymm hle hge

/-! ### Where a ray leaves the polytope -/

section Ray

variable {ι : Type*} [Fintype ι] (f : ι → V) (c : ι → ℝ)

/-- The polytope cut out by the half spaces `⟪r, f i⟫ ≤ c i`. -/
def halfSpacePolytope : Set V := {r | ∀ i, ⟪r, f i⟫ ≤ c i}

omit [Fintype ι] in
/-- **A ray leaves a polytope exactly once.**  With `t` the smallest scale
allowed by the faces the ray runs into, `t • d` is still inside. -/
theorem boundaryScale_smul_mem {d : V} {t : ℝ} (ht : 0 ≤ t) (hc : ∀ i, 0 ≤ c i)
    (hmin : ∀ i, 0 < ⟪d, f i⟫ → t * ⟪d, f i⟫ ≤ c i) :
    t • d ∈ halfSpacePolytope f c := by
  intro i
  rw [real_inner_smul_left]
  rcases lt_or_ge 0 ⟪d, f i⟫ with hpos | hnonpos
  · exact hmin i hpos
  · exact le_trans (mul_nonpos_of_nonneg_of_nonpos ht hnonpos) (hc i)

omit [Fintype ι] in
/-- Past that scale the ray is outside: the face that set the scale is crossed. -/
theorem notMem_of_boundaryScale_lt {d : V} {t s : ℝ} {i : ι} (hface : 0 < ⟪d, f i⟫)
    (heq : t * ⟪d, f i⟫ = c i) (hs : t < s) : s • d ∉ halfSpacePolytope f c := by
  intro hmem
  have := hmem i
  rw [real_inner_smul_left] at this
  nlinarith [mul_lt_mul_of_pos_right hs hface]

/-- The scale itself: the least of the ratios over the faces the ray runs into,
which is what `WignerSeitzCell.boundary_scale` computes. -/
theorem exists_isLeast_boundaryScale [DecidableEq ι] {d : V}
    (hne : ∃ i, 0 < ⟪d, f i⟫) :
    ∃ i₀, 0 < ⟪d, f i₀⟫ ∧ ∀ i, 0 < ⟪d, f i⟫ →
      c i₀ / ⟪d, f i₀⟫ ≤ c i / ⟪d, f i⟫ := by
  classical
  obtain ⟨j, hj⟩ := hne
  have hnonempty : (Finset.univ.filter fun i => 0 < ⟪d, f i⟫).Nonempty :=
    ⟨j, by simpa using hj⟩
  obtain ⟨i₀, hi₀mem, hi₀⟩ :=
    Finset.exists_min_image _ (fun i => c i / ⟪d, f i⟫) hnonempty
  refine ⟨i₀, (Finset.mem_filter.1 hi₀mem).2, fun i hi => ?_⟩
  exact hi₀ i (Finset.mem_filter.2 ⟨Finset.mem_univ i, hi⟩)

end Ray

/-! ### The volume of the zone -/

open Matrix

/-- **The zone has volume `(2π)ⁿ / |det A|`.**  The first Brillouin zone is the
Wigner–Seitz cell of the reciprocal lattice, and a Wigner–Seitz cell tiles with
the volume of its lattice, so this determinant is the volume the code reports. -/
theorem det_reciprocalBasis {n : Type*} [Fintype n] [DecidableEq n] (A : Matrix n n ℝ) :
    (reciprocalBasis A).det = (2 * Real.pi) ^ Fintype.card n / A.det := by
  unfold reciprocalBasis
  rw [Matrix.det_smul, det_transpose, Matrix.det_nonsing_inv, Ring.inverse_eq_inv, div_eq_mul_inv]

end Cellstine
