import Mathlib

/-!
# A slab of alternating planes is either stoichiometric or symmetric, never both

Cutting a binary compound along a plane whose atomic layers alternate between
the two species -- the `(1 1 1)` face of rocksalt is the standard example -- puts
the caller in front of a choice they cannot avoid.  Take `L` layers of the stack
`A B A B …`:

* the cell holds `⌈L / 2⌉` planes of `A` and `⌊L / 2⌋` planes of `B`, so it holds
  equal numbers of the two species -- a whole number of `A B` formula units --
  exactly when `L` is even;
* its two faces are the layers `0` and `L - 1`, which are the same species
  exactly when `L` is odd.

So no thickness gives both at once: an even cut is stoichiometric but exposes
`A` below and `B` above, which is Tasker's type III polar surface and needs a
dipole correction, and an odd cut has matching faces but carries one plane of
`A` in excess.  This is what `interface/surface/termination.py` reports, and the
statements below are the arithmetic behind the two notes it prints.

## Main results

* `Cellstine.card_layersA`, `Cellstine.card_layersB` — how many planes of each
  species a cut of `L` layers holds.
* `Cellstine.stoichiometric_iff_even` — the cut holds equal numbers exactly when
  `L` is even.
* `Cellstine.terminations_eq_iff_odd` — the two faces are the same species
  exactly when `L` is odd.
* `Cellstine.not_stoichiometric_and_symmetric` — so a nonempty cut never has
  both, and `Cellstine.excess_of_odd` — an odd cut is exactly one plane of `A`
  in excess.
-/

namespace Cellstine

/-- The species of layer `i` of an alternating binary stack: `true` is `A`. -/
def altLayer (i : ℕ) : Bool := i % 2 = 0

/-- The `A` planes among the first `L` layers. -/
def layersA (L : ℕ) : Finset ℕ := (Finset.range L).filter fun i => altLayer i = true

/-- The `B` planes among the first `L` layers. -/
def layersB (L : ℕ) : Finset ℕ := (Finset.range L).filter fun i => altLayer i = false

theorem card_layersA (L : ℕ) : (layersA L).card = (L + 1) / 2 := by
  induction L with
  | zero => simp [layersA]
  | succ n ih =>
    have hsplit : layersA (n + 1) =
        if altLayer n = true then insert n (layersA n) else layersA n := by
      unfold layersA
      rw [Finset.range_add_one, Finset.filter_insert]
    by_cases h : altLayer n = true
    · have hnot : n ∉ layersA n := by simp [layersA]
      rw [hsplit, if_pos h, Finset.card_insert_of_notMem hnot, ih]
      have : n % 2 = 0 := by simpa [altLayer] using h
      omega
    · rw [hsplit, if_neg h, ih]
      have : n % 2 = 1 := by
        have : ¬ n % 2 = 0 := by simpa [altLayer] using h
        omega
      omega

theorem card_layersB (L : ℕ) : (layersB L).card = L / 2 := by
  induction L with
  | zero => simp [layersB]
  | succ n ih =>
    have hsplit : layersB (n + 1) =
        if altLayer n = false then insert n (layersB n) else layersB n := by
      unfold layersB
      rw [Finset.range_add_one, Finset.filter_insert]
    by_cases h : altLayer n = false
    · have hnot : n ∉ layersB n := by simp [layersB]
      rw [hsplit, if_pos h, Finset.card_insert_of_notMem hnot, ih]
      have : n % 2 = 1 := by
        have : ¬ n % 2 = 0 := by simpa [altLayer] using h
        omega
      omega
    · rw [hsplit, if_neg h, ih]
      have : n % 2 = 0 := by
        have : altLayer n = true := by
          simpa [altLayer, Bool.not_eq_false] using h
        simpa [altLayer] using this
      omega

/-- The cut holds a whole number of `A B` formula units exactly when it has an
even number of layers. -/
theorem stoichiometric_iff_even (L : ℕ) : (layersA L).card = (layersB L).card ↔ 2 ∣ L := by
  rw [card_layersA, card_layersB]
  omega

/-- The two faces of a nonempty cut are the same species exactly when it has an
odd number of layers. -/
theorem terminations_eq_iff_odd {L : ℕ} (hL : 0 < L) :
    altLayer 0 = altLayer (L - 1) ↔ ¬ (2 ∣ L) := by
  unfold altLayer
  constructor
  · intro h
    have h1 : (L - 1) % 2 = 0 := by
      simpa using h.symm
    omega
  · intro h
    have h1 : (L - 1) % 2 = 0 := by omega
    simp [h1]

/-- An alternating stack is never both stoichiometric and equally terminated. -/
theorem not_stoichiometric_and_symmetric {L : ℕ} (hL : 0 < L) :
    ¬ ((layersA L).card = (layersB L).card ∧ altLayer 0 = altLayer (L - 1)) := by
  rintro ⟨hstoich, hterm⟩
  exact ((terminations_eq_iff_odd hL).mp hterm) ((stoichiometric_iff_even L).mp hstoich)

/-- An odd cut carries exactly one plane of `A` more than it carries of `B`. -/
theorem excess_of_odd {L : ℕ} (hL : ¬ (2 ∣ L)) :
    (layersA L).card = (layersB L).card + 1 := by
  rw [card_layersA, card_layersB]
  omega

end Cellstine
