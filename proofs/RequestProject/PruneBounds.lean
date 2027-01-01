import Mathlib
import RequestProject.LagrangeGauss
import RequestProject.SublatticeIntersection

/-!
# Pruning the multi-layer combination search

`moire/search/nlayer.py` must pick one bilayer match per upper layer and
intersect the base supercells those matches ask for.  Enumerating that with a
flat product over the per-layer lists costs `limit ^ layers` intersections, so
`viable_combinations` instead walks the layers depth first and abandons a
prefix as soon as the prefix alone already breaks the atom count limit or the
cell length limit.

That is only legitimate because both limits are **monotone**: the shared cell
of a longer prefix is a sublattice of the shared cell of a shorter one, and a
sublattice can only have more atoms in its cell and a longer second basis
vector.  This file proves exactly those two statements, and the two "the prefix
already fails, so every extension fails" corollaries the walk uses.

* `Cellstine.prefixAtoms_le_stackAtoms` — the atom count the code computes from
  a prefix is a lower bound for the atom count of every stack extending it.
  The count is `|det S| * n₀ + ∑ᵢ |det S / det Aᵢ| * |det Bᵢ| * nᵢ`; passing to
  a sublattice multiplies `|det S|` and every quotient by the same index.
* `Cellstine.prune_atoms_sound` — hence a prefix over budget can be dropped.
* `Cellstine.second_gram_le_of_sublattice` — the second successive minimum is
  monotone: the longer vector of a reduced basis of a sublattice is at least as
  long as the longer vector of a reduced basis of the lattice.
* `Cellstine.second_norm_sq_le_of_sublattice` — the same in plane vectors,
  which is the form `reduce_supercell` reports.
* `Cellstine.prune_length_sound` — hence a prefix whose cell is already too long
  can be dropped.

The shape filters (aspect ratio, cell angles) are deliberately absent: they are
*not* monotone, and the code applies them only to complete stacks.

## Main results

* `Cellstine.prefixAtoms_le_stackAtoms`, `Cellstine.prune_atoms_sound`
* `Cellstine.second_gram_le_of_sublattice`, `Cellstine.prune_length_sound`
-/

namespace Cellstine

open Matrix Finset

variable {n : ℕ}

/-! ### The atom count only grows -/

/-- Passing to a sublattice multiplies the cell determinant by the index, and
that index is at least one in absolute value. -/
theorem exists_index_of_rowLattice_le {S T : Matrix (Fin n) (Fin n) ℤ}
    (hT : T.det ≠ 0) (hTS : rowLattice T ≤ rowLattice S) :
    ∃ c : ℤ, T.det = S.det * c ∧ 1 ≤ |c| := by
  obtain ⟨c, hc⟩ := det_dvd_of_rowLattice_le hTS
  refine ⟨c, hc, Int.one_le_abs ?_⟩
  rintro rfl
  exact hT (by simpa using hc)

/-- **The prefix bound is a lower bound.**

`S` is the cell shared by the layers a prefix has already fixed and `T` the
cell shared by a whole stack extending it, so `T` generates a sublattice of
`S`.  Each fixed layer `i` contributes `|det S / det Aᵢ|` copies of its own
supercell to the prefix and `|det T / det Aᵢ|` copies to the stack, and `qᵢ`,
`rᵢ` name those quotients.  With `N` the atom count of the base cell and `wᵢ`
the atoms one copy of layer `i` carries, the prefix count never exceeds the
stack count — the walk in `viable_combinations` may therefore compare the
prefix count against the budget. -/
theorem prefixAtoms_le_stackAtoms {m : ℕ} {S T : Matrix (Fin n) (Fin n) ℤ}
    {A : Fin m → Matrix (Fin n) (Fin n) ℤ} {q r w : Fin m → ℤ} {s t : Finset (Fin m)}
    {N : ℤ} (hN : 0 ≤ N) (hw : ∀ i, 0 ≤ w i)
    (hS : S.det ≠ 0) (hT : T.det ≠ 0)
    (hTS : rowLattice T ≤ rowLattice S) (hst : s ⊆ t)
    (hq : ∀ i ∈ s, S.det = q i * (A i).det)
    (hr : ∀ i ∈ t, T.det = r i * (A i).det) :
    |S.det| * N + ∑ i ∈ s, |q i| * w i ≤ |T.det| * N + ∑ i ∈ t, |r i| * w i := by
  obtain ⟨c, hc, hc1⟩ := exists_index_of_rowLattice_le hT hTS
  have habs : |T.det| = |S.det| * |c| := by rw [hc, abs_mul]
  have hbase : |S.det| * N ≤ |T.det| * N := by
    have : |S.det| ≤ |T.det| := by
      rw [habs]
      exact le_mul_of_one_le_right (abs_nonneg _) hc1
    exact mul_le_mul_of_nonneg_right this hN
  have hterm : ∀ i ∈ s, |q i| * w i ≤ |r i| * w i := by
    intro i hi
    have hAdet : (A i).det ≠ 0 := by
      intro h0
      exact hS (by rw [hq i hi, h0, mul_zero])
    have hri : r i = q i * c := by
      have h1 : r i * (A i).det = (q i * c) * (A i).det := by
        rw [← hr i (hst hi), hc, hq i hi]; ring
      exact mul_right_cancel₀ hAdet h1
    have : |q i| ≤ |r i| := by
      rw [hri, abs_mul]
      exact le_mul_of_one_le_right (abs_nonneg _) hc1
    exact mul_le_mul_of_nonneg_right this (hw i)
  have hsum : ∑ i ∈ s, |q i| * w i ≤ ∑ i ∈ t, |r i| * w i := by
    refine le_trans (Finset.sum_le_sum hterm) ?_
    refine Finset.sum_le_sum_of_subset_of_nonneg hst ?_
    intro i _ _
    exact mul_nonneg (abs_nonneg _) (hw i)
  exact add_le_add hbase hsum

/-- **Dropping a prefix over budget is sound.**  If the prefix already asks for
more atoms than the budget allows, so does every stack extending it. -/
theorem prune_atoms_sound {m : ℕ} {S T : Matrix (Fin n) (Fin n) ℤ}
    {A : Fin m → Matrix (Fin n) (Fin n) ℤ} {q r w : Fin m → ℤ} {s t : Finset (Fin m)}
    {N budget : ℤ} (hN : 0 ≤ N) (hw : ∀ i, 0 ≤ w i)
    (hS : S.det ≠ 0) (hT : T.det ≠ 0)
    (hTS : rowLattice T ≤ rowLattice S) (hst : s ⊆ t)
    (hq : ∀ i ∈ s, S.det = q i * (A i).det)
    (hr : ∀ i ∈ t, T.det = r i * (A i).det)
    (hover : budget < |S.det| * N + ∑ i ∈ s, |q i| * w i) :
    budget < |T.det| * N + ∑ i ∈ t, |r i| * w i :=
  lt_of_lt_of_le hover (prefixAtoms_le_stackAtoms hN hw hS hT hTS hst hq hr)

/-! ### The cell only gets longer -/

/-- The squared length of `m b₁ + n b₂` written as a Gram value. -/
theorem gramValue_dotProduct (b₁ b₂ : Fin 2 → ℝ) (m n : ℤ) :
    ((m : ℝ) • b₁ + (n : ℝ) • b₂) ⬝ᵥ ((m : ℝ) • b₁ + (n : ℝ) • b₂)
      = gramValue (b₁ ⬝ᵥ b₁) (b₁ ⬝ᵥ b₂) (b₂ ⬝ᵥ b₂) m n := by
  simp only [gramValue, add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul,
    smul_eq_mul, dotProduct_comm b₂ b₁]
  ring

/-- **The second successive minimum is monotone.**

`(A, B, C)` is the Gram triple of a reduced basis of a plane lattice and
`(A', B', C')` that of a reduced basis of a sublattice, the second basis
expressed in the first by the nonsingular integer matrix `![![m₁, n₁], ![m₂, n₂]]`.
Then the longer vector of the sublattice basis is at least as long as the
longer vector of the lattice basis, which is what lets `viable_combinations`
compare the prefix cell against the length limit. -/
theorem second_gram_le_of_sublattice {A B C A' B' C' : ℝ}
    (h : IsReducedGram A B C) (h' : IsReducedGram A' B' C')
    {m₁ n₁ m₂ n₂ : ℤ} (hdet : m₁ * n₂ - m₂ * n₁ ≠ 0)
    (hA' : A' = gramValue A B C m₁ n₁) (hC' : C' = gramValue A B C m₂ n₂) :
    C ≤ C' := by
  by_cases hn₂ : n₂ = 0
  · have hn₁ : n₁ ≠ 0 := by
      rintro rfl
      exact hdet (by rw [hn₂]; ring)
    have : C ≤ A' := by rw [hA']; exact second_minimum h hn₁
    exact this.trans h'.le
  · rw [hC']
    exact second_minimum h hn₂

/-- The plane-vector form of `Cellstine.second_gram_le_of_sublattice`: the form
in which `reduce_supercell` reports the two cell vectors. -/
theorem second_norm_sq_le_of_sublattice {b₁ b₂ d₁ d₂ : Fin 2 → ℝ}
    (h : IsReducedGram (b₁ ⬝ᵥ b₁) (b₁ ⬝ᵥ b₂) (b₂ ⬝ᵥ b₂))
    (h' : IsReducedGram (d₁ ⬝ᵥ d₁) (d₁ ⬝ᵥ d₂) (d₂ ⬝ᵥ d₂))
    {m₁ n₁ m₂ n₂ : ℤ} (hdet : m₁ * n₂ - m₂ * n₁ ≠ 0)
    (hd₁ : d₁ = (m₁ : ℝ) • b₁ + (n₁ : ℝ) • b₂)
    (hd₂ : d₂ = (m₂ : ℝ) • b₁ + (n₂ : ℝ) • b₂) :
    b₂ ⬝ᵥ b₂ ≤ d₂ ⬝ᵥ d₂ := by
  refine second_gram_le_of_sublattice h h' hdet ?_ ?_
  · rw [hd₁]; exact gramValue_dotProduct b₁ b₂ m₁ n₁
  · rw [hd₂]; exact gramValue_dotProduct b₁ b₂ m₂ n₂

/-- **Dropping a prefix whose cell is already too long is sound.**  A limit on
the longer cell vector broken by the prefix is broken by every extension. -/
theorem prune_length_sound {A B C A' B' C' limit : ℝ}
    (h : IsReducedGram A B C) (h' : IsReducedGram A' B' C')
    {m₁ n₁ m₂ n₂ : ℤ} (hdet : m₁ * n₂ - m₂ * n₁ ≠ 0)
    (hA' : A' = gramValue A B C m₁ n₁) (hC' : C' = gramValue A B C m₂ n₂)
    (hover : limit ^ 2 < C) : limit ^ 2 < C' :=
  lt_of_lt_of_le hover (second_gram_le_of_sublattice h h' hdet hA' hC')

end Cellstine
