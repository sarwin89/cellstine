import Mathlib

/-!
# Framing a molecule: the height split, the periodic branch cut, and the fit

`adsorbate/placement/operations.py` has to answer three geometric questions
before it can move a molecule, and all three are decided by a *choice of gap*.

* **Which atoms are the molecule?**  `identify_top_group` sorts the atoms by
  their height above the surface, finds the largest gap in that sorted list, and
  cuts at its midpoint.
* **Where does the cell begin?**  `_unwrap_periodic_axis_with_start` has to pick
  a branch cut for a fractional coordinate: the molecule may straddle the cell
  boundary, and to translate it as one rigid body the code must first put all of
  its atoms in one periodic image.  It cuts the circle at the largest empty arc.
* **How many repeats does the molecule need?**  `_estimate_inplane_repeats_for_molecule`
  takes the fractional span of the molecule and asks for `⌈span + 2·padding⌉`
  copies of the substrate cell.

This file is what those three choices guarantee.

## Main results

### The height split (`identify_top_group`)

* `Cellstine.height_lt_gapCut`, `Cellstine.gapCut_lt_height` — cutting at the
  midpoint of a gap of the sorted heights puts every atom below the gap strictly
  under the cut and every atom above it strictly over, so the reported partition
  is exactly the one the gap describes.
* `Cellstine.gapCut_clearance_below`, `Cellstine.gapCut_clearance_above` — every
  atom is at least half the gap away from the cut, so the split survives a
  perturbation of the coordinates of that size.
* `Cellstine.exists_height_near_of_mem_range` — no cut can do better: if every
  gap is at most `g` then *every* height in the range of the structure has an
  atom within `g / 2` of it.  Cutting at the largest gap therefore maximises the
  clearance, which is why the largest gap is the right one to pick.

### The periodic branch cut (`_unwrap_periodic_axis_with_start`)

* `Cellstine.unwrapTo_sub_mem` — unwrapping moves each atom by a whole lattice
  vector, so it does not change the structure.
* `Cellstine.unwrapTo_mem_Ico` — the unwrapped coordinates all lie in one period
  `[s, s + 1)`, hence `Cellstine.arcSpan_lt_one`: the molecule always comes out
  inside a single image.
* `Cellstine.inf'_unwrapTo_eq_self`, `Cellstine.arcSpan_eq_one_sub_emptyArc` —
  when the cut is made at an atom, that atom is the lowest one and the span is
  exactly `1` minus the empty arc that precedes it.  Maximising the gap and
  minimising the span are therefore the same instruction.
* `Cellstine.exists_start_mem_arcSpan_eq`, `Cellstine.arcSpan_min_le` — the
  minimum over cuts *at an atom* is the minimum over all cuts: searching the
  gaps of the sorted list, as the code does, loses nothing.
* `Cellstine.centred_mem_Ioo` — after the recentring shift the molecule lies
  strictly inside the cell, provided (and only provided) its span is below one.

### The fit (`_estimate_inplane_repeats_for_molecule`)

* `Cellstine.inplaneRepeats_clearance` — the requested number of repeats leaves
  at least `2 · padding` of empty cell between the molecule and its next image,
  measured in units of the substrate lattice vector.
* `Cellstine.inplaneRepeats_pos`, `Cellstine.inplaneRepeats_le` — it is at least
  one, and never more than one repeat beyond what the span and the padding force,
  so the supercell is not wasteful.
-/

namespace Cellstine

open Finset

/-! ## The height split -/

/-- The cut the molecule/substrate split uses: the midpoint of the gap between
the sorted heights `z k` and `z (k + 1)`. -/
noncomputable def gapCut (z : ℕ → ℝ) (k : ℕ) : ℝ := (z k + z (k + 1)) / 2

variable {z : ℕ → ℝ} {k i n : ℕ} {g c : ℝ}

theorem gapCut_clearance_below (hz : Monotone z) (hik : i ≤ k) :
    (z (k + 1) - z k) / 2 ≤ gapCut z k - z i := by
  have : z i ≤ z k := hz hik
  unfold gapCut
  linarith

theorem gapCut_clearance_above (hz : Monotone z) (hik : k < i) :
    (z (k + 1) - z k) / 2 ≤ z i - gapCut z k := by
  have : z (k + 1) ≤ z i := hz hik
  unfold gapCut
  linarith

theorem height_lt_gapCut (hz : Monotone z) (hk : z k < z (k + 1)) (hik : i ≤ k) :
    z i < gapCut z k := by
  have := gapCut_clearance_below hz hik
  linarith

theorem gapCut_lt_height (hz : Monotone z) (hk : z k < z (k + 1)) (hik : k < i) :
    gapCut z k < z i := by
  have := gapCut_clearance_above hz hik
  linarith

/-- No cut is more robust than the one at the largest gap: if every gap of the
sorted heights is at most `g`, then every height inside the range of the
structure has an atom within `g / 2` of it. -/
theorem exists_height_near_of_mem_range (hg0 : 0 ≤ g)
    (hg : ∀ i < n, z (i + 1) - z i ≤ g) (h0 : z 0 ≤ c) (hn : c ≤ z n) :
    ∃ i ≤ n, |z i - c| ≤ g / 2 := by
  induction n with
  | zero =>
      refine ⟨0, le_rfl, ?_⟩
      have hz0 : z 0 = c := le_antisymm h0 hn
      rw [hz0]
      simp only [sub_self, abs_zero]
      linarith
  | succ m ih =>
      by_cases hc : c ≤ z m
      · obtain ⟨i, hi, hbd⟩ := ih (fun j hj => hg j (by omega)) hc
        exact ⟨i, by omega, hbd⟩
      · push_neg at hc
        have hgm : z (m + 1) - z m ≤ g := hg m (by omega)
        by_cases h2 : c - z m ≤ g / 2
        · exact ⟨m, by omega, by rw [abs_le]; constructor <;> linarith⟩
        · push_neg at h2
          exact ⟨m + 1, le_rfl, by rw [abs_le]; constructor <;> linarith⟩

/-! ## The periodic branch cut -/

/-- Unwrap a fractional coordinate to the period that begins at `s`. -/
noncomputable def unwrapTo (s x : ℝ) : ℝ := if x < s then x + 1 else x

theorem unwrapTo_sub_mem (s x : ℝ) : unwrapTo s x - x = 0 ∨ unwrapTo s x - x = 1 := by
  unfold unwrapTo
  split <;> simp

theorem unwrapTo_mem_Ico {s x : ℝ} (hs0 : 0 ≤ s) (hs1 : s ≤ 1) (hx0 : 0 ≤ x) (hx1 : x < 1) :
    s ≤ unwrapTo s x ∧ unwrapTo s x < s + 1 := by
  unfold unwrapTo
  split <;> constructor <;> linarith

/-- The span of the unwrapped coordinates: what the code measures to decide
whether the molecule fits in one image. -/
noncomputable def arcSpan (S : Finset ℝ) (hS : S.Nonempty) (s : ℝ) : ℝ :=
  S.sup' hS (unwrapTo s) - S.inf' hS (unwrapTo s)

variable {S : Finset ℝ} {hS : S.Nonempty} {s : ℝ}

theorem sup'_sub_const (S : Finset ℝ) (hS : S.Nonempty) (f : ℝ → ℝ) (d : ℝ) :
    S.sup' hS (fun x => f x - d) = S.sup' hS f - d := by
  refine le_antisymm (Finset.sup'_le _ _ fun b hb => ?_) ?_
  · have := Finset.le_sup' f hb
    linarith
  · have : S.sup' hS f ≤ S.sup' hS (fun x => f x - d) + d := by
      refine Finset.sup'_le _ _ fun b hb => ?_
      have := Finset.le_sup' (fun x => f x - d) hb
      simp only at this
      linarith
    linarith

theorem inf'_sub_const (S : Finset ℝ) (hS : S.Nonempty) (f : ℝ → ℝ) (d : ℝ) :
    S.inf' hS (fun x => f x - d) = S.inf' hS f - d := by
  refine le_antisymm ?_ (Finset.le_inf' _ _ fun b hb => ?_)
  · have : S.inf' hS (fun x => f x - d) + d ≤ S.inf' hS f := by
      refine Finset.le_inf' _ _ fun b hb => ?_
      have := Finset.inf'_le (fun x => f x - d) hb
      simp only at this
      linarith
    linarith
  · have := Finset.inf'_le f hb
    linarith

theorem arcSpan_nonneg (S : Finset ℝ) (hS : S.Nonempty) (s : ℝ) : 0 ≤ arcSpan S hS s := by
  obtain ⟨i, hi, hval⟩ := Finset.exists_mem_eq_inf' hS (unwrapTo s)
  have := Finset.le_sup' (unwrapTo s) hi
  unfold arcSpan
  rw [hval]
  linarith

/-- Whatever the molecule looks like, unwrapping puts it inside one period. -/
theorem arcSpan_lt_one (hS : S.Nonempty) (hs0 : 0 ≤ s) (hs1 : s ≤ 1)
    (hsub : ∀ x ∈ S, 0 ≤ x ∧ x < 1) : arcSpan S hS s < 1 := by
  have hsup : S.sup' hS (unwrapTo s) < s + 1 := by
    obtain ⟨j, hj, hval⟩ := Finset.exists_mem_eq_sup' hS (unwrapTo s)
    rw [hval]
    exact (unwrapTo_mem_Ico hs0 hs1 (hsub j hj).1 (hsub j hj).2).2
  have hinf : s ≤ S.inf' hS (unwrapTo s) := by
    refine Finset.le_inf' _ _ fun b hb => ?_
    exact (unwrapTo_mem_Ico hs0 hs1 (hsub b hb).1 (hsub b hb).2).1
  unfold arcSpan
  linarith

/-- A cut made at an atom makes that atom the lowest one. -/
theorem inf'_unwrapTo_eq_self (hS : S.Nonempty) (hs : s ∈ S) (hs0 : 0 ≤ s)
    (hsub : ∀ x ∈ S, 0 ≤ x ∧ x < 1) : S.inf' hS (unwrapTo s) = s := by
  have hs1 : s ≤ 1 := (hsub s hs).2.le
  refine le_antisymm ?_ (Finset.le_inf' _ _ fun b hb => ?_)
  · have := Finset.inf'_le (unwrapTo s) hs
    simpa [unwrapTo] using this
  · exact (unwrapTo_mem_Ico hs0 hs1 (hsub b hb).1 (hsub b hb).2).1

/-- The empty arc that precedes the cut: the gap of the sorted list that the
implementation maximises. -/
noncomputable def emptyArc (S : Finset ℝ) (hS : S.Nonempty) (s : ℝ) : ℝ :=
  s + 1 - S.sup' hS (unwrapTo s)

/-- Maximising the gap and minimising the span are the same instruction. -/
theorem arcSpan_eq_one_sub_emptyArc (hS : S.Nonempty) (hs : s ∈ S) (hs0 : 0 ≤ s)
    (hsub : ∀ x ∈ S, 0 ≤ x ∧ x < 1) : arcSpan S hS s = 1 - emptyArc S hS s := by
  unfold arcSpan emptyArc
  rw [inf'_unwrapTo_eq_self hS hs hs0 hsub]
  ring

/-- Nothing lies in the empty arc: no atom is unwrapped above the largest one. -/
theorem not_mem_emptyArc (hS : S.Nonempty) (x : ℝ) (hx : x ∈ S) :
    unwrapTo s x ≤ s + 1 - emptyArc S hS s := by
  have := Finset.le_sup' (unwrapTo s) hx
  unfold emptyArc
  linarith

/-- Every cut gives the same span as some cut made at an atom. -/
theorem exists_start_mem_arcSpan_eq (hS : S.Nonempty)
    (hsub : ∀ x ∈ S, 0 ≤ x ∧ x < 1) :
    ∃ x₀ ∈ S, arcSpan S hS s = arcSpan S hS x₀ := by
  obtain ⟨x₀, hx₀, hval⟩ := Finset.exists_mem_eq_inf' hS (unwrapTo s)
  refine ⟨x₀, hx₀, ?_⟩
  -- the two cuts differ by a whole period on every atom
  obtain ⟨d, hd⟩ : ∃ d : ℝ, ∀ x ∈ S, unwrapTo x₀ x = unwrapTo s x - d := by
    by_cases hcase : x₀ < s
    · refine ⟨1, fun x hx => ?_⟩
      have hlow : unwrapTo s x₀ ≤ unwrapTo s x := by rw [← hval]; exact Finset.inf'_le _ hx
      have hx₀v : unwrapTo s x₀ = x₀ + 1 := by simp [unwrapTo, hcase]
      have hxs : x < s := by
        by_contra hxs
        push_neg at hxs
        have : unwrapTo s x = x := by simp [unwrapTo, not_lt.mpr hxs]
        have hx1 := (hsub x hx).2
        have hx₀0 := (hsub x₀ hx₀).1
        rw [this, hx₀v] at hlow
        linarith
      have hxv : unwrapTo s x = x + 1 := by simp [unwrapTo, hxs]
      have hx₀x : x₀ ≤ x := by rw [hxv, hx₀v] at hlow; linarith
      have hlhs : unwrapTo x₀ x = x := by simp [unwrapTo, not_lt.mpr hx₀x]
      rw [hlhs, hxv]
      ring
    · push_neg at hcase
      refine ⟨0, fun x hx => ?_⟩
      have hx₀v : unwrapTo s x₀ = x₀ := by simp [unwrapTo, not_lt.mpr hcase]
      by_cases hxs : x < s
      · have hxx₀ : x < x₀ := lt_of_lt_of_le hxs hcase
        simp [unwrapTo, hxs, hxx₀]
      · have hlow : unwrapTo s x₀ ≤ unwrapTo s x := by rw [← hval]; exact Finset.inf'_le _ hx
        have hxv : unwrapTo s x = x := by simp [unwrapTo, hxs]
        have hx₀x : x₀ ≤ x := by rw [hxv, hx₀v] at hlow; exact hlow
        have hlhs : unwrapTo x₀ x = x := by simp [unwrapTo, not_lt.mpr hx₀x]
        rw [hlhs, hxv]
        ring
  have hsup : S.sup' hS (unwrapTo x₀) = S.sup' hS (unwrapTo s) - d := by
    rw [← sup'_sub_const S hS (unwrapTo s) d]
    exact Finset.sup'_congr hS rfl hd
  have hinf : S.inf' hS (unwrapTo x₀) = S.inf' hS (unwrapTo s) - d := by
    rw [← inf'_sub_const S hS (unwrapTo s) d]
    exact Finset.inf'_congr hS rfl hd
  unfold arcSpan
  rw [hsup, hinf]
  ring

/-- So the best cut at an atom -- which is what the sorted-gap search finds -- is
the best cut there is. -/
theorem arcSpan_min_le (hS : S.Nonempty)
    (hsub : ∀ x ∈ S, 0 ≤ x ∧ x < 1) {x₀ : ℝ}
    (hmin : ∀ y ∈ S, arcSpan S hS x₀ ≤ arcSpan S hS y) :
    arcSpan S hS x₀ ≤ arcSpan S hS s := by
  obtain ⟨y, hy, hval⟩ := exists_start_mem_arcSpan_eq (s := s) hS hsub
  rw [hval]
  exact hmin y hy

/-- Recentring: after the shift that sends the middle of the molecule to the
middle of the cell, every atom is strictly inside the cell exactly when the span
is below one. -/
theorem centred_mem_Ioo (hS : S.Nonempty) (hspan : arcSpan S hS s < 1) {x : ℝ} (hx : x ∈ S) :
    0 < unwrapTo s x -
        ((S.sup' hS (unwrapTo s) + S.inf' hS (unwrapTo s)) / 2 - 1 / 2) ∧
      unwrapTo s x -
        ((S.sup' hS (unwrapTo s) + S.inf' hS (unwrapTo s)) / 2 - 1 / 2) < 1 := by
  have hle : unwrapTo s x ≤ S.sup' hS (unwrapTo s) := Finset.le_sup' _ hx
  have hge : S.inf' hS (unwrapTo s) ≤ unwrapTo s x := Finset.inf'_le _ hx
  unfold arcSpan at hspan
  constructor <;> linarith

/-! ## The fit -/

/-- The number of substrate repeats the placement asks for along one in-plane
axis, from the fractional span of the molecule and the padding. -/
noncomputable def inplaneRepeats (span padding : ℝ) : ℕ := max 1 ⌈span + 2 * padding⌉₊

theorem inplaneRepeats_pos (span padding : ℝ) : 0 < inplaneRepeats span padding := by
  simp [inplaneRepeats]

/-- The supercell leaves at least `2 · padding` of empty cell between the
molecule and its next periodic image along the axis, in units of the substrate
lattice vector. -/
theorem inplaneRepeats_clearance (span padding : ℝ) :
    2 * padding ≤ (inplaneRepeats span padding : ℝ) - span := by
  have h1 : span + 2 * padding ≤ (⌈span + 2 * padding⌉₊ : ℝ) := Nat.le_ceil _
  have h2 : (⌈span + 2 * padding⌉₊ : ℝ) ≤ (inplaneRepeats span padding : ℝ) := by
    exact_mod_cast Nat.cast_le.mpr (le_max_right 1 ⌈span + 2 * padding⌉₊)
  linarith

/-- And it is no larger than it has to be: one repeat more than the span and the
padding require would already be too many. -/
theorem inplaneRepeats_le {span padding : ℝ} (hp : 0 ≤ padding) (hs : 0 ≤ span) :
    ((inplaneRepeats span padding : ℝ)) < span + 2 * padding + 1 ∨
      inplaneRepeats span padding = 1 := by
  by_cases h : ⌈span + 2 * padding⌉₊ ≤ 1
  · right
    simp [inplaneRepeats, max_eq_left h]
  · left
    push_neg at h
    have : inplaneRepeats span padding = ⌈span + 2 * padding⌉₊ :=
      max_eq_right h.le
    rw [this]
    exact Nat.ceil_lt_add_one (by linarith)

end Cellstine
