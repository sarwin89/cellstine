import Mathlib

/-!
# Choosing a basis of a lattice given by generators

The centring translations of a decorated cell, together with the three unit
translations, generate the translation lattice of the structure, and
`core.symmetry3d.primitive_cell` has to turn that generating set into a basis.
It does so with a Hermite normal form: a sequence of row operations, each of
which leaves the generated subgroup alone.

Two statements justify that choice.

* `Cellstine.span_insert_add_smul` — the elimination step of the normal form,
  replacing a generator `u` by `u + k v`, generates the same subgroup, whatever
  the other generators are.
* `Cellstine.span_generators_eq_top` with `Cellstine.one_zero_not_mem_span_pair`
  — a basis cannot in general be *selected* from the generating set: the three
  vectors `(2, 0)`, `(0, 3)` and `(1, 1)` generate the whole of `ℤ²` while no two
  of them do.  This is why the earlier search for a triple of centring
  translations that happened to have the right determinant was replaced.
-/

namespace Cellstine

/-- **The elimination step preserves the lattice.**  Adding an integer multiple
of one generator to another leaves the generated subgroup unchanged, and the
remaining generators `S` come along untouched. -/
theorem span_insert_add_smul {M : Type*} [AddCommGroup M] (S : Set M) (u v : M) (k : ℤ) :
    Submodule.span ℤ (insert (u + k • v) (insert v S))
      = Submodule.span ℤ (insert u (insert v S)) := by
  apply le_antisymm
  · rw [Submodule.span_le]
    rintro w (rfl | hw)
    · exact Submodule.add_mem _ (Submodule.subset_span (by simp))
        (Submodule.smul_mem _ _ (Submodule.subset_span (by simp)))
    · exact Submodule.subset_span (by simp only [Set.mem_insert_iff] at hw ⊢; tauto)
  · rw [Submodule.span_le]
    rintro w (rfl | hw)
    · have h1 : w + k • v ∈ Submodule.span ℤ (insert (w + k • v) (insert v S)) :=
        Submodule.subset_span (by simp)
      have h2 : v ∈ Submodule.span ℤ (insert (w + k • v) (insert v S)) :=
        Submodule.subset_span (by simp)
      simpa using Submodule.sub_mem _ h1 (Submodule.smul_mem _ k h2)
    · exact Submodule.subset_span (by simp only [Set.mem_insert_iff] at hw ⊢; tauto)

/-- The generating set of the example: three vectors of the plane lattice. -/
def planeGenerators : Set (ℤ × ℤ) := {(2, 0), (0, 3), (1, 1)}

/-- The three generators span the whole integer plane lattice. -/
theorem span_generators_eq_top : Submodule.span ℤ planeGenerators = ⊤ := by
  rw [eq_top_iff]
  rintro w -
  have h1 : ((2 : ℤ), (0 : ℤ)) ∈ Submodule.span ℤ planeGenerators :=
    Submodule.subset_span (by simp [planeGenerators])
  have h2 : ((0 : ℤ), (3 : ℤ)) ∈ Submodule.span ℤ planeGenerators :=
    Submodule.subset_span (by simp [planeGenerators])
  have h3 : ((1 : ℤ), (1 : ℤ)) ∈ Submodule.span ℤ planeGenerators :=
    Submodule.subset_span (by simp [planeGenerators])
  have hcomb := Submodule.add_mem _
    (Submodule.add_mem _ (Submodule.smul_mem _ (-w.1 + w.2) h1)
      (Submodule.smul_mem _ (-w.1 + w.2) h2))
    (Submodule.smul_mem _ (3 * w.1 - 2 * w.2) h3)
  have hw : (-w.1 + w.2) • ((2 : ℤ), (0 : ℤ)) + (-w.1 + w.2) • ((0 : ℤ), (3 : ℤ))
      + (3 * w.1 - 2 * w.2) • ((1 : ℤ), (1 : ℤ)) = w := by
    ext <;> simp <;> ring
  rwa [hw] at hcomb

/-- **No two of the generators suffice.**  Every two-element subset of the
generating set misses `(1, 0)`, so a basis cannot be selected from the
generators; a normal form has to be computed instead. -/
theorem one_zero_not_mem_span_pair {u v : ℤ × ℤ} (hu : u ∈ planeGenerators)
    (hv : v ∈ planeGenerators) (huv : u ≠ v) :
    ((1 : ℤ), (0 : ℤ)) ∉ Submodule.span ℤ ({u, v} : Set (ℤ × ℤ)) := by
  intro hmem
  obtain ⟨a, b, hab⟩ := Submodule.mem_span_pair.mp hmem
  have hfst := congrArg Prod.fst hab
  have hsnd := congrArg Prod.snd hab
  simp only [planeGenerators, Set.mem_insert_iff, Set.mem_singleton_iff] at hu hv
  rcases hu with rfl | rfl | rfl <;> rcases hv with rfl | rfl | rfl <;>
      simp_all <;> omega

/-- The whole generating set does span, so the failure above is genuinely about
*selecting* a basis and not about the lattice being smaller than it looks. -/
theorem one_zero_mem_span_generators :
    ((1 : ℤ), (0 : ℤ)) ∈ Submodule.span ℤ planeGenerators := by
  rw [span_generators_eq_top]
  trivial

end Cellstine
