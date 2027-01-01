import Mathlib

/-!
# Stacking order and interface registry of close-packed slabs

This module is the machine-checked counterpart of
`interface/surface/stacking.py`, which lets a user reverse the stacking order of
a slab (`ABCABC` against `CBACBA`) and choose which layer meets which across an
interface, while reporting only the genuinely different options.

## The model

The layers of a close-packed slab sit on three cosets of a triangular lattice,
labelled `A`, `B`, `C`, i.e. on `ZMod 3`.  A whole interface is therefore a word
of *steps* in `ZMod 3`: the layer-to-layer steps of the bottom slab, then the
step across the contact, then the layer-to-layer steps of the top slab.

Two gauge freedoms act on the labels, and both are proved below to be gauge
freedoms of the *labels* only, not of the structure:

* the origin is arbitrary, so every label may be translated by one constant;
  only differences survive, which is why `A-A`, `B-B` and `C-C` are one and the
  same contact (`translate_increments`, `contact_classes_card`);
* the direction that counts as `A → B → C` is arbitrary, and swapping it is
  realised by a reflection, which negates every step (`mirrorWord`).

On top of that, an interface whose two slabs may trade places can be turned
over, which reverses the word as well as negating it (`flipWord`).  The two
operations generate a Klein four-group (`mirror_flip_comm`), and the number of
orbits is exactly the number of options the code reports:

| Reported by `enumerate_registry_options` | Formal statement |
| --- | --- |
| `A-A`, `B-B`, `C-C` are one contact | `Cellstine.contact_classes_card` |
| a global relabelling leaves the steps alone | `Cellstine.translate_increments` |
| reflecting the interface negates every step | `Cellstine.mirrorWord_wordOf` |
| turning it over reverses and negates the word | `Cellstine.flipWord_wordOf` |
| the labelled combinations are all different structures | `Cellstine.wordOf_injOn` |
| two chiral slabs: 12 labelled, 6 distinct | `Cellstine.chiral_card`, `Cellstine.mirror_classes_card` |
| two interchangeable slabs: 5 distinct | `Cellstine.full_classes_card` |
| exactly one further pair merges when they are interchangeable | `Cellstine.full_classes_succ`, `Cellstine.twin_contacts_merge` |
| two monolayers: 2 distinct contacts | `Cellstine.monolayer_classes_card` |

What is *not* formalised, because it is the modelling assumption rather than a
theorem, is that negating the word is the same structure as reflecting it and
that reversing it is the same structure as turning it over; the end-to-end tests
in `tests/test_interface_stacking_build.py` check that on the structures the
builder actually writes.
-/

namespace Cellstine

open Finset

/-! ## The origin gauge: only differences of labels are physical -/

/-- Translating every layer label by one constant leaves every layer-to-layer
step unchanged: the origin of the `A`/`B`/`C` labelling is a gauge choice. -/
theorem translate_increments (L : ℕ → ZMod 3) (c : ZMod 3) (i : ℕ) :
    (L (i + 1) + c) - (L i + c) = L (i + 1) - L i := by
  ring

/-- Two contacts related by a global relabelling are the same contact, and the
difference of the two labels is a complete invariant of that relabelling. -/
theorem contact_eq_iff (a b a' b' : ZMod 3) :
    (∃ c : ZMod 3, a' = a + c ∧ b' = b + c) ↔ b' - a' = b - a := by
  constructor
  · rintro ⟨c, rfl, rfl⟩
    ring
  · intro h
    refine ⟨a' - a, by ring, ?_⟩
    have : b' = b + (a' - a) := by linear_combination h
    exact this

/-- The nine labelled contacts fall into three classes, one for each value of
the difference: `A-A`, `B-B` and `C-C` are one option, and so on. -/
theorem contact_classes_card :
    ((univ : Finset (ZMod 3 × ZMod 3)).image (fun p => p.2 - p.1)).card = 3 := by
  decide

/-- There are nine labelled contacts to begin with. -/
theorem labelled_contacts_card : (univ : Finset (ZMod 3 × ZMod 3)).card = 9 := by
  decide

/-! ## Interface words and the two operations acting on them -/

/-- A stacking configuration: the layer step of the bottom slab, the step across
the contact, and the layer step of the top slab.  A step of `1` reads `ABCABC`
and a step of `2` reads `ACBACB`; a step of `0` is not close packed. -/
abbrev StackingConfig := ZMod 3 × ZMod 3 × ZMod 3

/-- The whole interface written as one word of steps: `k` steps inside the
bottom slab, the contact step, then `k` steps inside the top slab. -/
def word (b : ZMod 3) (k : ℕ) (d t : ZMod 3) : List (ZMod 3) :=
  List.replicate k b ++ d :: List.replicate k t

/-- The word of a configuration, for two slabs of `k + 1` layers each. -/
def wordOf (c : StackingConfig) (k : ℕ) : List (ZMod 3) := word c.1 k c.2.1 c.2.2

/-- Reflecting the interface in a vertical plane negates every step. -/
def mirrorWord (w : List (ZMod 3)) : List (ZMod 3) := w.map (fun x => -x)

/-- Turning the interface over reverses the word and negates it. -/
def flipWord (w : List (ZMod 3)) : List (ZMod 3) := (mirrorWord w).reverse

/-- Reflection acting on configurations. -/
def mirrorCfg (c : StackingConfig) : StackingConfig := (-c.1, -c.2.1, -c.2.2)

/-- Turning over acting on configurations: the two slabs also trade places. -/
def flipCfg (c : StackingConfig) : StackingConfig := (-c.2.2, -c.2.1, -c.1)

theorem mirrorWord_wordOf (c : StackingConfig) (k : ℕ) :
    mirrorWord (wordOf c k) = wordOf (mirrorCfg c) k := by
  simp [mirrorWord, wordOf, word, mirrorCfg]

theorem flipWord_wordOf (c : StackingConfig) (k : ℕ) :
    flipWord (wordOf c k) = wordOf (flipCfg c) k := by
  simp [flipWord, mirrorWord, wordOf, word, flipCfg]

theorem mirrorWord_involutive : Function.Involutive mirrorWord := by
  intro w
  simp [mirrorWord, List.map_map]

theorem flipWord_involutive : Function.Involutive flipWord := by
  intro w
  simp [flipWord, mirrorWord, List.map_reverse, List.map_map]

/-- Reflecting and turning over commute, so the two operations generate a Klein
four-group whose fourth element is plain reversal. -/
theorem mirror_flip_comm (w : List (ZMod 3)) :
    mirrorWord (flipWord w) = flipWord (mirrorWord w) := by
  simp [flipWord, mirrorWord, List.map_reverse, List.map_map]

theorem mirror_flip_eq_reverse (w : List (ZMod 3)) :
    mirrorWord (flipWord w) = w.reverse := by
  simp [flipWord, mirrorWord, List.map_reverse, List.map_map]

theorem mirrorCfg_involutive : Function.Involutive mirrorCfg := by
  intro c
  revert c
  decide

theorem flipCfg_involutive : Function.Involutive flipCfg := by
  intro c
  revert c
  decide

theorem mirrorCfg_flipCfg (c : StackingConfig) :
    mirrorCfg (flipCfg c) = flipCfg (mirrorCfg c) := by
  decide +revert +kernel

/-- Different labelled configurations really are different words, so nothing is
lost by working with configurations instead of structures. -/
theorem wordOf_injective {k : ℕ} (hk : k ≠ 0) : Function.Injective (fun c => wordOf c k) := by
  rintro ⟨b, d, t⟩ ⟨b', d', t'⟩ h
  simp only [wordOf, word] at h
  have hlen : (List.replicate k b).length = (List.replicate k b').length := by simp
  obtain ⟨h1, h2⟩ := List.append_inj h hlen
  obtain ⟨hd, hrest⟩ := List.cons_eq_cons.mp h2
  have hb := List.replicate_right_injective hk h1
  have ht := List.replicate_right_injective hk hrest
  simp [hb, hd, ht]

theorem wordOf_injOn {k : ℕ} (hk : k ≠ 0) (s : Set StackingConfig) :
    Set.InjOn (fun c => wordOf c k) s :=
  (wordOf_injective hk).injOn

/-! ## Counting the distinct options -/

/-- The configurations of two close-packed slabs that each stack `ABC` or `ACB`:
twelve labelled combinations, two senses for either slab times three contacts. -/
def chiral : Finset StackingConfig := univ.filter (fun c => c.1 ≠ 0 ∧ c.2.2 ≠ 0)

/-- The orbit of a configuration under reflection alone. -/
def mirrorOrbit (c : StackingConfig) : Finset StackingConfig := {c, mirrorCfg c}

/-- The orbit of a configuration under reflection and turning over. -/
def fullOrbit (c : StackingConfig) : Finset StackingConfig :=
  {c, mirrorCfg c, flipCfg c, mirrorCfg (flipCfg c)}

theorem mirrorOrbit_mirrorCfg (c : StackingConfig) :
    mirrorOrbit (mirrorCfg c) = mirrorOrbit c := by
  decide +revert +kernel

theorem fullOrbit_mirrorCfg (c : StackingConfig) : fullOrbit (mirrorCfg c) = fullOrbit c := by
  decide +revert +kernel

theorem fullOrbit_flipCfg (c : StackingConfig) : fullOrbit (flipCfg c) = fullOrbit c := by
  decide +revert +kernel

/-- Two configurations share an orbit exactly when they share its canonical
label, which is what the enumeration uses to drop the duplicates. -/
theorem fullOrbit_eq_iff (c c' : StackingConfig) :
    fullOrbit c = fullOrbit c' ↔ c' ∈ fullOrbit c := by
  decide +revert +kernel

theorem mirrorOrbit_eq_iff (c c' : StackingConfig) :
    mirrorOrbit c = mirrorOrbit c' ↔ c' ∈ mirrorOrbit c := by
  decide +revert +kernel

/-- Twelve labelled combinations for two chiral slabs. -/
theorem chiral_card : chiral.card = 12 := by decide

/-- Six of them are distinct once the labelling gauge is removed: reflecting the
whole interface is not a new structure. -/
theorem mirror_classes_card : (chiral.image mirrorOrbit).card = 6 := by decide

/-- Five are distinct when the two slabs can trade places, because the interface
may then also be turned over. -/
theorem full_classes_card : (chiral.image fullOrbit).card = 5 := by decide

/-- Interchangeable slabs merge exactly one further pair of options. -/
theorem full_classes_succ :
    (chiral.image fullOrbit).card + 1 = (chiral.image mirrorOrbit).card := by decide

/-- The pair that merges: the two twinned contacts of an `ABC` slab on a
reversed `ACB` slab are one and the same boundary, seen from either side. -/
theorem twin_contacts_merge :
    fullOrbit (1, 1, 2) = fullOrbit (1, 2, 2) ∧ mirrorOrbit (1, 1, 2) ≠ mirrorOrbit (1, 2, 2) := by
  decide +revert +kernel

/-- The three contacts of two slabs stacked the same way stay distinct. -/
theorem same_sense_contacts_distinct :
    ((({(1, 0, 1), (1, 1, 1), (1, 2, 1)} : Finset StackingConfig)).image fullOrbit).card = 3 := by
  decide

/-! ## Monolayers -/

/-- A single layer has no stacking sense of its own, so its word is just the
contact step and the only operation left is reflection: two distinct contacts,
the eclipsed one and the hollow one. -/
theorem monolayer_classes_card :
    ((univ : Finset (ZMod 3)).image (fun d => ({d, -d} : Finset (ZMod 3)))).card = 2 := by
  decide

theorem wordOf_zero (c : StackingConfig) : wordOf c 0 = [c.2.1] := by
  simp [wordOf, word]

end Cellstine
