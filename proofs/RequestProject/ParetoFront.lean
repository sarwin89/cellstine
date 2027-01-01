import Mathlib

/-!
# The Pareto front the moiré search shortlists

A wide moiré search returns tens of thousands of admissible supercells.  Only a
handful of them are worth writing out, and `moire/search/results.py` decides
which by keeping the whole Pareto front of *(atom count, relative strain)* and
filling the remaining budget with the smallest cells in rank order.  The front
itself is computed by `_pareto_front` in `moire/search/gram_pairs.py`, which is
not a pairwise comparison at all: it sorts the candidates by
`(first cost, second cost, index)` and keeps a candidate exactly when its second
cost is strictly below the running minimum of the second costs seen so far.

This file proves that this running-minimum sweep really is the Pareto front, and
that the shortlist therefore loses nothing a user could want.

* `Cellstine.Pareto.IsRecord` is the sweep's own condition, stated directly:
  the candidate beats every candidate that sorts before it on the second cost.
  `Cellstine.Pareto.isRecord_iff_lt_runningMin` restates it as the comparison
  against the running minimum that the implementation actually evaluates, and
  `Cellstine.Pareto.isRecord_of_predecessors_eq_empty` covers the first
  candidate, where the implementation seeds the running minimum with `+∞`.
* `Cellstine.Pareto.isRecord_iff_not_dominated` — the sweep keeps a candidate
  exactly when nothing that sorts earlier is at least as good in *both* costs.
* `Cellstine.Pareto.eq_costs_of_isRecord_of_le` — a kept candidate is
  undominated outright: anything at least as good in both costs has exactly the
  same two costs.
* `Cellstine.Pareto.exists_isRecord_le` — and nothing is lost: every candidate,
  kept or not, is matched or beaten in both costs by a kept one.  With
  `Cellstine.Pareto.exists_mem_le_of_isRecord_subset` this is the guarantee the
  shortlist rests on, for any shortlist that contains the front.
* `Cellstine.Pareto.eq_of_isRecord_of_first_eq`,
  `Cellstine.Pareto.second_lt_of_isRecord_of_first_lt` — the front is a strict
  staircase: distinct kept candidates have distinct first costs, and the one
  with the larger first cost has the strictly smaller second cost.  In
  particular the front is an antichain, and it never contains two copies of the
  same candidate geometry.

The costs are taken in an arbitrary linear order, so the statements apply to the
`(atom count, strain)` pair the search uses whichever of the two is stored as an
integer.
-/

namespace Cellstine
namespace Pareto

open Finset

variable {α : Type*} [LinearOrder α] {n : ℕ} {f s : Fin n → α}

/-- The sort key of `_pareto_front`: candidates are ordered by first cost, ties
broken by second cost, and remaining ties by the original index.  Because the
index is part of the key, the order is strict and total. -/
def key (f s : Fin n → α) (i : Fin n) : α ×ₗ (α ×ₗ ℕ) :=
  toLex (f i, toLex (s i, (i : ℕ)))

/-- `Before f s j i` says that `j` is scanned before `i`. -/
def Before (f s : Fin n → α) (j i : Fin n) : Prop := key f s j < key f s i

theorem before_iff {j i : Fin n} :
    Before f s j i ↔
      f j < f i ∨ f j = f i ∧ (s j < s i ∨ s j = s i ∧ (j : ℕ) < (i : ℕ)) := by
  unfold Before key
  rw [Prod.Lex.toLex_lt_toLex]
  simp [Prod.Lex.toLex_lt_toLex]

/-- Scanning earlier never means a larger first cost. -/
theorem first_le_of_before {j i : Fin n} (h : Before f s j i) : f j ≤ f i := by
  rcases before_iff.1 h with h | ⟨h, -⟩
  · exact h.le
  · exact h.le

/-- A candidate that is at least as good in both costs, and is not the candidate
itself, is scanned earlier or later; if its costs differ it is scanned earlier. -/
theorem before_of_le_of_ne {j i : Fin n} (hf : f j ≤ f i) (hs : s j ≤ s i)
    (hne : f j ≠ f i ∨ s j ≠ s i) : Before f s j i := by
  rw [before_iff]
  rcases eq_or_lt_of_le hf with hfe | hfl
  · refine Or.inr ⟨hfe, Or.inl ?_⟩
    rcases hne with h | h
    · exact absurd hfe h
    · exact lt_of_le_of_ne hs h
  · exact Or.inl hfl

/-- The condition the sweep evaluates: `i` is kept when its second cost is
strictly below the second cost of every candidate scanned before it. -/
def IsRecord (f s : Fin n → α) (i : Fin n) : Prop := ∀ j, Before f s j i → s i < s j

/-- The candidates scanned before `i`. -/
noncomputable def predecessors (f s : Fin n → α) (i : Fin n) : Finset (Fin n) :=
  open Classical in univ.filter (fun j => Before f s j i)

theorem mem_predecessors {j i : Fin n} : j ∈ predecessors f s i ↔ Before f s j i := by
  classical
  simp [predecessors]

/-- The implementation's form of the test: the second cost is compared against
the running minimum of the second costs already scanned. -/
theorem isRecord_iff_lt_runningMin {i : Fin n} (h : (predecessors f s i).Nonempty) :
    IsRecord f s i ↔ s i < (predecessors f s i).inf' h s := by
  rw [Finset.lt_inf'_iff]
  exact ⟨fun hr j hj => hr j (mem_predecessors.1 hj),
    fun hr j hj => hr j (mem_predecessors.2 hj)⟩

/-- The first candidate scanned is always kept — the implementation seeds the
running minimum with `+∞`. -/
theorem isRecord_of_predecessors_eq_empty {i : Fin n} (h : predecessors f s i = ∅) :
    IsRecord f s i := by
  intro j hj
  exact absurd (mem_predecessors.2 hj) (by simp [h])

/-- **The sweep computes the Pareto front.**  A candidate survives exactly when
no candidate scanned before it is at least as good in both costs. -/
theorem isRecord_iff_not_dominated {i : Fin n} :
    IsRecord f s i ↔ ¬ ∃ j, Before f s j i ∧ f j ≤ f i ∧ s j ≤ s i := by
  constructor
  · rintro hr ⟨j, hb, -, hs⟩
    exact absurd hs (not_le.2 (hr j hb))
  · intro h j hb
    by_contra hs
    exact h ⟨j, hb, first_le_of_before hb, not_lt.1 hs⟩

/-- A kept candidate is undominated outright, not merely among the candidates
scanned before it: anything at least as good in both costs has the same two
costs. -/
theorem eq_costs_of_isRecord_of_le {i j : Fin n} (hi : IsRecord f s i)
    (hf : f j ≤ f i) (hs : s j ≤ s i) : f j = f i ∧ s j = s i := by
  by_contra h
  have hne : f j ≠ f i ∨ s j ≠ s i := by
    by_contra hc
    push_neg at hc
    exact h ⟨hc.1, hc.2⟩
  exact absurd hs (not_le.2 (hi j (before_of_le_of_ne hf hs hne)))

/-- No kept candidate is strictly dominated. -/
theorem not_strictly_dominated_of_isRecord {i j : Fin n} (hi : IsRecord f s i)
    (hf : f j ≤ f i) (hs : s j ≤ s i) (hlt : f j < f i ∨ s j < s i) : False := by
  obtain ⟨h1, h2⟩ := eq_costs_of_isRecord_of_le hi hf hs
  rcases hlt with h | h
  · exact absurd h1 h.ne
  · exact absurd h2 h.ne

/-- **Nothing is lost.**  Every candidate is matched or beaten, in both costs at
once, by a candidate the sweep keeps. -/
theorem exists_isRecord_le (f s : Fin n → α) (i : Fin n) :
    ∃ k, IsRecord f s k ∧ f k ≤ f i ∧ s k ≤ s i := by
  classical
  set D : Finset (Fin n) := univ.filter (fun j => f j ≤ f i ∧ s j ≤ s i) with hD
  have hiD : i ∈ D := by simp [hD]
  obtain ⟨k, hkD, hmin⟩ := D.exists_min_image (key f s) ⟨i, hiD⟩
  have hk : f k ≤ f i ∧ s k ≤ s i := by simpa [hD] using hkD
  refine ⟨k, ?_, hk.1, hk.2⟩
  intro j hj
  by_contra hs
  push_neg at hs
  have hjD : j ∈ D := by
    have hfj : f j ≤ f i := le_trans (first_le_of_before hj) hk.1
    simp [hD, hfj, le_trans hs hk.2]
  exact absurd (hmin j hjD) (not_le.2 hj)

/-- The guarantee the shortlist rests on: any selection that contains the whole
front still matches or beats every candidate in both costs. -/
theorem exists_mem_le_of_isRecord_subset {S : Finset (Fin n)}
    (hS : ∀ k, IsRecord f s k → k ∈ S) (i : Fin n) :
    ∃ k ∈ S, f k ≤ f i ∧ s k ≤ s i := by
  obtain ⟨k, hk, hf, hs⟩ := exists_isRecord_le f s i
  exact ⟨k, hS k hk, hf, hs⟩

/-- Two kept candidates with the same first cost are the same candidate. -/
theorem eq_of_isRecord_of_first_eq {k k' : Fin n} (hk : IsRecord f s k)
    (hk' : IsRecord f s k') (hf : f k = f k') : k = k' := by
  have hs : s k = s k' := by
    rcases le_total (s k) (s k') with h | h
    · exact (eq_costs_of_isRecord_of_le hk' hf.le h).2
    · exact ((eq_costs_of_isRecord_of_le hk hf.ge h).2).symm
  by_contra hne
  have hidx : (k : ℕ) ≠ (k' : ℕ) := fun h => hne (Fin.ext h)
  rcases lt_or_gt_of_ne hidx with h | h
  · exact absurd hs.le (not_le.2 (hk' k (before_iff.2 (Or.inr ⟨hf, Or.inr ⟨hs, h⟩⟩))))
  · exact absurd hs.ge (not_le.2 (hk k' (before_iff.2 (Or.inr ⟨hf.symm, Or.inr ⟨hs.symm, h⟩⟩))))

/-- **The front is a strict staircase.**  Between two kept candidates, a larger
first cost is always paid for by a strictly smaller second cost — so the front
is an antichain, and every one of its members is a genuinely different
trade-off. -/
theorem second_lt_of_isRecord_of_first_lt {k k' : Fin n} (hk' : IsRecord f s k')
    (hf : f k < f k') : s k' < s k := by
  by_contra h
  exact absurd (eq_costs_of_isRecord_of_le hk' hf.le (not_lt.1 h)).1 hf.ne

end Pareto
end Cellstine
