import Mathlib

/-!
# Reading a structure along a direction: which atoms form a layer

`defect analyse` groups the atoms into *atomic planes* by projecting them onto
the chosen direction of observation and cutting the sorted list of projections
wherever a consecutive gap exceeds the tolerance.  That single sweep is a claim
about a graph: two atoms are *linked* when their heights differ by at most the
tolerance, and a layer ought to be a connected component of that relation.  The
sweep and the components agree, and this file proves it, together with the
invariances that make the reading physical.

## Main results

* `Cellstine.linked_iff_smallGaps` — for heights read in increasing order, two
  atoms are joined by a chain of tolerance-sized steps exactly when every
  consecutive gap between them is within the tolerance.  So the one-pass
  clustering in `defect/analysis.py` really is the single-linkage partition,
  and no pair of atoms has to be compared directly.
* `Cellstine.layerIndex_eq_iff_linked` — the plane number the census prints,
  one plus the number of oversized gaps below an atom, is constant on exactly
  those components: two atoms carry the same plane number iff they are linked.
* `Cellstine.layerIndex_mono` — plane numbers grow with height, so plane 1 is
  the bottom of the structure and the last plane its top, which is what
  `--layers top`, `--layers bottom` and a negative plane index rely on.
* `Cellstine.linked_neg`, `Cellstine.linked_add_const` — looking the other way
  along the direction of observation, or moving the origin, changes no layer:
  the same atoms share a plane.
* `Cellstine.layerIndex_reverse_add` — and the numbering is exactly reversed:
  the plane numbers an atom is given by the two readings add up to one more
  than the number of planes.
* `Cellstine.exists_int_combination_iff_gcd_dvd` — the heights a crystal
  translation can take along the `(h k l)` normal are the multiples of
  `gcd (h, k, l) / ‖g‖`.  That is the plane spacing `core/directions.py`
  reports for a direction of observation, and the reason it divides the fitted
  indices by their common divisor.
-/

namespace Cellstine

/-! ### Layers as connected components -/

/-- Two atoms are adjacent when their heights differ by at most the tolerance. -/
def Adjacent (p : ℕ → ℝ) (t : ℝ) (i j : ℕ) : Prop := |p i - p j| ≤ t

theorem adjacent_symm {p : ℕ → ℝ} {t : ℝ} {i j : ℕ} (h : Adjacent p t i j) :
    Adjacent p t j i := by
  unfold Adjacent at *
  rwa [abs_sub_comm]

/-- Two atoms lie in one layer when a chain of tolerance-sized steps joins them. -/
def Linked (p : ℕ → ℝ) (t : ℝ) : ℕ → ℕ → Prop := Relation.ReflTransGen (Adjacent p t)

theorem linked_refl (p : ℕ → ℝ) (t : ℝ) (i : ℕ) : Linked p t i i :=
  Relation.ReflTransGen.refl

theorem linked_of_adjacent {p : ℕ → ℝ} {t : ℝ} {i j : ℕ} (h : Adjacent p t i j) :
    Linked p t i j :=
  Relation.ReflTransGen.single h

theorem linked_trans {p : ℕ → ℝ} {t : ℝ} {i j k : ℕ} (hij : Linked p t i j)
    (hjk : Linked p t j k) : Linked p t i k :=
  hij.trans hjk

/-- Every consecutive gap inside `[i, j)` is within the tolerance. -/
def SmallGaps (p : ℕ → ℝ) (t : ℝ) (i j : ℕ) : Prop :=
  ∀ k, i ≤ k → k < j → p (k + 1) - p k ≤ t

/-- A chain of tolerance-sized steps cannot cross an oversized gap. -/
theorem smallGaps_of_linked {p : ℕ → ℝ} {t : ℝ} (hmono : Monotone p) {i j : ℕ}
    (h : Linked p t i j) : SmallGaps p t i j := by
  by_contra hgap
  unfold SmallGaps at hgap
  push_neg at hgap
  obtain ⟨m, hm, hmj, hlt⟩ := hgap
  -- No step of the chain can jump the gap at `m`, so the whole chain stays at
  -- or below `m`, which `m < j` contradicts.
  have key : ∀ a b : ℕ, Linked p t a b → a ≤ m → b ≤ m := by
    intro a b hab
    induction hab with
    | refl => exact fun h => h
    | @tail b c _ hbc ih =>
        intro ha
        have hb : b ≤ m := ih ha
        by_contra hc
        push_neg at hc
        have h1 : p (m + 1) ≤ p c := hmono hc
        have h2 : p b ≤ p m := hmono hb
        have h3 : p c - p b ≤ t := by
          have := abs_le.mp hbc
          linarith [this.1]
        linarith
  exact absurd (key i j h hm) (by omega)

/-- Conversely, consecutive steps within the tolerance chain the atoms together. -/
theorem linked_of_smallGaps {p : ℕ → ℝ} {t : ℝ} (hmono : Monotone p) {i j : ℕ}
    (hij : i ≤ j) (h : SmallGaps p t i j) : Linked p t i j := by
  obtain ⟨n, rfl⟩ : ∃ n, j = i + n := ⟨j - i, by omega⟩
  clear hij
  induction n with
  | zero => exact Relation.ReflTransGen.refl
  | succ n ih =>
      have hstep : SmallGaps p t i (i + n) := fun k hk _ => h k hk (by omega)
      have hlink : Linked p t i (i + n) := ih hstep
      have hgap : p (i + n + 1) - p (i + n) ≤ t := h (i + n) (by omega) (by omega)
      have hrise : 0 ≤ p (i + n + 1) - p (i + n) := by
        have := hmono (Nat.le_succ (i + n))
        linarith
      have hadj : Adjacent p t (i + n) (i + n + 1) := by
        unfold Adjacent
        rw [abs_sub_comm, abs_of_nonneg hrise]
        exact hgap
      exact hlink.tail hadj

/-- **The one-pass clustering is the single-linkage partition.**  For heights
read in increasing order, a chain of tolerance-sized steps joins two atoms
exactly when no consecutive gap between them exceeds the tolerance. -/
theorem linked_iff_smallGaps {p : ℕ → ℝ} {t : ℝ} (hmono : Monotone p) {i j : ℕ}
    (hij : i ≤ j) : Linked p t i j ↔ SmallGaps p t i j :=
  ⟨smallGaps_of_linked hmono, linked_of_smallGaps hmono hij⟩

/-! ### The number the census prints -/

open Classical in
/-- The plane number of an atom: one plus the number of oversized gaps below it. -/
noncomputable def layerIndex (p : ℕ → ℝ) (t : ℝ) (k : ℕ) : ℕ :=
  1 + ((Finset.range k).filter fun m => t < p (m + 1) - p m).card

theorem layerIndex_zero (p : ℕ → ℝ) (t : ℝ) : layerIndex p t 0 = 1 := by
  classical
  simp [layerIndex]

/-- Plane numbers grow with height: plane 1 is the bottom of the structure. -/
theorem layerIndex_mono (p : ℕ → ℝ) (t : ℝ) : Monotone (layerIndex p t) := by
  classical
  intro i j hij
  have hsub : ((Finset.range i).filter fun m => t < p (m + 1) - p m) ⊆
      ((Finset.range j).filter fun m => t < p (m + 1) - p m) := by
    intro x hx
    simp only [Finset.mem_filter, Finset.mem_range] at hx ⊢
    exact ⟨lt_of_lt_of_le hx.1 hij, hx.2⟩
  simpa [layerIndex] using Finset.card_le_card hsub

theorem layerIndex_eq_iff_smallGaps {p : ℕ → ℝ} {t : ℝ} {i j : ℕ} (hij : i ≤ j) :
    layerIndex p t i = layerIndex p t j ↔ SmallGaps p t i j := by
  classical
  have hsplit : (Finset.range j).filter (fun m => t < p (m + 1) - p m) =
      ((Finset.range i).filter fun m => t < p (m + 1) - p m) ∪
        ((Finset.Ico i j).filter fun m => t < p (m + 1) - p m) := by
    rw [← Finset.filter_union, Finset.range_eq_Ico,
      Finset.Ico_union_Ico_eq_Ico (Nat.zero_le i) hij]
  have hdisj : Disjoint ((Finset.range i).filter fun m => t < p (m + 1) - p m)
      ((Finset.Ico i j).filter fun m => t < p (m + 1) - p m) := by
    refine Finset.disjoint_filter_filter ?_
    rw [Finset.range_eq_Ico]
    exact Finset.Ico_disjoint_Ico_consecutive 0 i j
  have hcard : ((Finset.range j).filter fun m => t < p (m + 1) - p m).card =
      ((Finset.range i).filter fun m => t < p (m + 1) - p m).card +
        ((Finset.Ico i j).filter fun m => t < p (m + 1) - p m).card := by
    rw [hsplit, Finset.card_union_of_disjoint hdisj]
  constructor
  · intro heq k hk hkj
    have hzero : ((Finset.Ico i j).filter fun m => t < p (m + 1) - p m).card = 0 := by
      simp only [layerIndex] at heq
      omega
    by_contra hgap
    push_neg at hgap
    have hmem : k ∈ (Finset.Ico i j).filter fun m => t < p (m + 1) - p m := by
      simp only [Finset.mem_filter, Finset.mem_Ico]
      exact ⟨⟨hk, hkj⟩, hgap⟩
    have := Finset.card_pos.mpr ⟨k, hmem⟩
    omega
  · intro hgaps
    have hempty : ((Finset.Ico i j).filter fun m => t < p (m + 1) - p m) = ∅ := by
      refine Finset.filter_eq_empty_iff.mpr ?_
      intro x hx
      simp only [Finset.mem_Ico] at hx
      exact not_lt.mpr (hgaps x hx.1 hx.2)
    simp only [layerIndex, hcard, hempty, Finset.card_empty, add_zero]

/-- **The printed plane number names the component.**  Two atoms carry the same
plane number exactly when a chain of tolerance-sized steps joins them, so the
census column and the physical layers agree. -/
theorem layerIndex_eq_iff_linked {p : ℕ → ℝ} {t : ℝ} (hmono : Monotone p) {i j : ℕ}
    (hij : i ≤ j) : layerIndex p t i = layerIndex p t j ↔ Linked p t i j := by
  rw [layerIndex_eq_iff_smallGaps hij, linked_iff_smallGaps hmono hij]

/-! ### The reading depends on neither the origin nor the sense -/

theorem linked_congr {p q : ℕ → ℝ} {t : ℝ}
    (h : ∀ a b : ℕ, Adjacent p t a b ↔ Adjacent q t a b) (i j : ℕ) :
    Linked p t i j ↔ Linked q t i j :=
  ⟨fun hl => Relation.ReflTransGen.mono (fun a b hab => (h a b).mp hab) hl,
    fun hl => Relation.ReflTransGen.mono (fun a b hab => (h a b).mpr hab) hl⟩

/-- Moving the origin along the direction of observation changes no layer. -/
theorem linked_add_const (p : ℕ → ℝ) (t c : ℝ) (i j : ℕ) :
    Linked (fun k => p k + c) t i j ↔ Linked p t i j := by
  refine linked_congr (fun a b => ?_) i j
  unfold Adjacent
  have hEq : p a + c - (p b + c) = p a - p b := by ring
  rw [hEq]

/-- **Looking the other way keeps the layers.**  Reversing the direction of
observation negates every height, which changes no distance, so exactly the
same atoms share a plane; only the numbering differs. -/
theorem linked_neg (p : ℕ → ℝ) (t : ℝ) (i j : ℕ) :
    Linked (fun k => -p k) t i j ↔ Linked p t i j := by
  refine linked_congr (fun a b => ?_) i j
  unfold Adjacent
  have hEq : -p a - -p b = -(p a - p b) := by ring
  rw [hEq, abs_neg]

/-- The gaps of the reversed reading are the gaps of the forward reading taken
in reverse order, so the two readings count the same oversized gaps. -/
theorem card_filter_reverse_gaps (g : ℕ → ℝ) (t : ℝ) (N k : ℕ) (hk : k ≤ N) :
    ((Finset.range k).filter fun m => t < g (N - 1 - m)).card +
      ((Finset.range (N - k)).filter fun m => t < g m).card =
      ((Finset.range N).filter fun m => t < g m).card := by
  classical
  have hsplit : (Finset.range N).filter (fun m => t < g m) =
      ((Finset.range (N - k)).filter fun m => t < g m) ∪
        ((Finset.Ico (N - k) N).filter fun m => t < g m) := by
    rw [← Finset.filter_union, Finset.range_eq_Ico,
      Finset.Ico_union_Ico_eq_Ico (Nat.zero_le _) (by omega)]
  have hdisj : Disjoint ((Finset.range (N - k)).filter fun m => t < g m)
      ((Finset.Ico (N - k) N).filter fun m => t < g m) := by
    refine Finset.disjoint_filter_filter ?_
    rw [Finset.range_eq_Ico]
    exact Finset.Ico_disjoint_Ico_consecutive 0 (N - k) N
  have hbij : ((Finset.range k).filter fun m => t < g (N - 1 - m)).card =
      ((Finset.Ico (N - k) N).filter fun m => t < g m).card := by
    refine Finset.card_nbij' (fun m => N - 1 - m) (fun m => N - 1 - m) ?_ ?_ ?_ ?_
    · intro m hm
      simp only [Finset.coe_filter, Finset.mem_range, Set.mem_setOf_eq] at hm
      simp only [Finset.coe_filter, Finset.mem_Ico, Set.mem_setOf_eq]
      exact ⟨⟨by omega, by omega⟩, hm.2⟩
    · intro m hm
      simp only [Finset.coe_filter, Finset.mem_Ico, Set.mem_setOf_eq] at hm
      simp only [Finset.coe_filter, Finset.mem_range, Set.mem_setOf_eq]
      refine ⟨by omega, ?_⟩
      have hEq : N - 1 - (N - 1 - m) = m := by omega
      rw [hEq]
      exact hm.2
    · intro m hm
      simp only [Finset.coe_filter, Finset.mem_range, Set.mem_setOf_eq] at hm
      show N - 1 - (N - 1 - m) = m
      omega
    · intro m hm
      simp only [Finset.coe_filter, Finset.mem_Ico, Set.mem_setOf_eq] at hm
      show N - 1 - (N - 1 - m) = m
      omega
  rw [hsplit, Finset.card_union_of_disjoint hdisj, hbij, Nat.add_comm]

/-- **Reversing the direction reverses the numbering.**  Reading the same `N`
gaps from the other end, the plane number an atom is given by one reading and
the plane number it is given by the other add up to one more than the number of
planes. -/
theorem layerIndex_reverse_add (p : ℕ → ℝ) (t : ℝ) (N k : ℕ) (hk : k ≤ N) :
    layerIndex (fun m => -p (N - m)) t k + layerIndex p t (N - k) =
      1 + layerIndex p t N := by
  classical
  have hfilter : ((Finset.range k).filter
      fun m => t < -p (N - (m + 1)) - -p (N - m)) =
      ((Finset.range k).filter fun m =>
        t < (fun x => p (x + 1) - p x) (N - 1 - m)) := by
    refine Finset.filter_congr ?_
    intro m hm
    simp only [Finset.mem_range] at hm
    have h1 : N - (m + 1) = N - 1 - m := by omega
    have h2 : N - m = N - 1 - m + 1 := by omega
    rw [h1, h2]
    constructor <;> intro h <;> · simp only at * ; linarith
  have hrev := card_filter_reverse_gaps (fun x => p (x + 1) - p x) t N k hk
  simp only [layerIndex]
  simp only [hfilter] at *
  omega

/-! ### The heights a crystal translation can take -/

/-- **The plane spacing of a direction of observation.**  Along the normal of
the `(h k l)` planes a lattice translation has height `(h u + k v + l w) / ‖g‖`,
and the integers reachable that way are exactly the multiples of
`gcd (h, k, l)`.  So the planes the crystal actually occupies are
`gcd (h, k, l) / ‖g‖` apart, which is the spacing `core/directions.py` reports
after dividing the fitted indices by their common divisor. -/
theorem exists_int_combination_iff_gcd_dvd (h k l n : ℤ) :
    (∃ u v w : ℤ, h * u + k * v + l * w = n) ↔ (Int.gcd (Int.gcd h k) l : ℤ) ∣ n := by
  have hdh : ((Int.gcd (Int.gcd h k) l : ℤ)) ∣ h :=
    dvd_trans (Int.gcd_dvd_left _ _) (Int.gcd_dvd_left _ _)
  have hdk : ((Int.gcd (Int.gcd h k) l : ℤ)) ∣ k :=
    dvd_trans (Int.gcd_dvd_left _ _) (Int.gcd_dvd_right _ _)
  have hdl : ((Int.gcd (Int.gcd h k) l : ℤ)) ∣ l := Int.gcd_dvd_right _ _
  constructor
  · rintro ⟨u, v, w, rfl⟩
    exact dvd_add (dvd_add (hdh.mul_right _) (hdk.mul_right _)) (hdl.mul_right _)
  · rintro ⟨c, rfl⟩
    have hab : (Int.gcd h k : ℤ) = h * Int.gcdA h k + k * Int.gcdB h k := Int.gcd_eq_gcd_ab h k
    have hab' : (Int.gcd (Int.gcd h k) l : ℤ) =
        (Int.gcd h k : ℤ) * Int.gcdA (Int.gcd h k) l + l * Int.gcdB (Int.gcd h k) l :=
      Int.gcd_eq_gcd_ab (Int.gcd h k) l
    refine ⟨Int.gcdA h k * Int.gcdA (Int.gcd h k) l * c,
      Int.gcdB h k * Int.gcdA (Int.gcd h k) l * c, Int.gcdB (Int.gcd h k) l * c, ?_⟩
    calc h * (Int.gcdA h k * Int.gcdA (Int.gcd h k) l * c)
          + k * (Int.gcdB h k * Int.gcdA (Int.gcd h k) l * c)
          + l * (Int.gcdB (Int.gcd h k) l * c)
        = ((h * Int.gcdA h k + k * Int.gcdB h k) * Int.gcdA (Int.gcd h k) l
            + l * Int.gcdB (Int.gcd h k) l) * c := by ring
      _ = ((Int.gcd h k : ℤ) * Int.gcdA (Int.gcd h k) l + l * Int.gcdB (Int.gcd h k) l) * c := by
            rw [← hab]
      _ = (Int.gcd (Int.gcd h k) l : ℤ) * c := by rw [← hab']

end Cellstine
