import Mathlib
import RequestProject.CenteringLattice

/-!
# Folding a layer onto its primitive in-plane cell

The moire search matches two *lattices*, so the cells it can report are decided
by the lattices of the two layers and not by whichever cell of them happens to
sit in the input file.  A layer handed in as a `2 x 2` supercell of itself used
to make every reported cell four times too large and delete the small ones
altogether, because no supercell of a `2 x 2` cell realises a 4-atom stack.
`core/symmetry3d.py::planar_primitive_layer` therefore folds each layer onto its
own primitive in-plane cell first.

Four things have to be true for that fold to be a *reduction of the cell* rather
than a change of the structure.

* **Only in-plane translations may be used.**  A translation with a genuine `c`
  component maps two atomic planes onto one and makes the layer thinner --- a
  different structure, not a smaller cell for the same one.  The translations
  that are allowed are those killed by the height map, and
  `Cellstine.Planar.planarTranslations` shows they still form a group, so the
  fold is by a genuine sublattice.
* **The layer normal is untouched.**  The Hermite basis the implementation
  builds is block triangular, with `c` itself as its third row;
  `Cellstine.Planar.planarBasis_row_two` and
  `Cellstine.Planar.vecMul_planarBasis_apply_two` say the folded cell has the
  same `c` vector and that no atom changes height.
* **No atom is lost.**  `Cellstine.Centering.card_folded_mul_card_eq` says the
  number of sites of the folded cell times the number of translations is the
  number of sites of the input: the folded cell has exactly the atomic density
  of the layer it came from.
* **The folded cell is short and right handed.**  The Lagrange--Gauss reduction
  of the two in-plane rows may swap them and so flip the handedness of the cell.
  `Cellstine.Planar.reduced2_neg_right` and
  `Cellstine.Planar.right_handed_of_reduced2` show that negating the second row
  restores the handedness while leaving the reduction conditions --- and hence
  the shortness of the cell --- exactly as they were.

## Main results

* `Cellstine.Planar.mem_planarTranslations`
* `Cellstine.Planar.card_planarTranslations_dvd`
* `Cellstine.Centering.card_folded_mul_card_eq`
* `Cellstine.Planar.planarBasis_row_two`, `Cellstine.Planar.det_planarBasis`
* `Cellstine.Planar.right_handed_of_reduced2`
-/

namespace Cellstine.Planar

open scoped Classical

/-! ## The in-plane translations still form a group -/

variable {G : Type*} [AddCommGroup G] {V : Type*} [AddCommGroup V]

/-- The translations of a finite set of sites that leave the height alone.

`height` is the additive map reading off the fractional coordinate along the
layer normal, valued in `ℝ/ℤ` for a periodic cell, so its kernel is exactly the
translations with integral third coordinate. -/
def planarTranslations (S : Finset G) (height : G →+ V) : AddSubgroup G :=
  Centering.translationSubgroup S ⊓ height.ker

@[simp] theorem mem_planarTranslations {S : Finset G} {height : G →+ V} {t : G} :
    t ∈ planarTranslations S height ↔ (∀ s ∈ S, t + s ∈ S) ∧ height t = 0 := by
  simp [planarTranslations, AddMonoidHom.mem_ker]

theorem planarTranslations_le (S : Finset G) (height : G →+ V) :
    planarTranslations S height ≤ Centering.translationSubgroup S := inf_le_left

/-- Refusing the vertical translations only ever removes translations: the
in-plane group sits inside the full translation group, so folding by it is
folding by a sublattice of the primitive lattice. -/
theorem planarTranslations_subset {S : Finset G} {height : G →+ V} {t : G}
    (ht : t ∈ planarTranslations S height) : ∀ s ∈ S, t + s ∈ S :=
  (mem_planarTranslations.mp ht).1

/-! ## Folding loses no atom -/

/-- The order of the in-plane translation group divides the number of sites, so
the folded cell has a whole number of atoms. -/
theorem card_planarTranslations_dvd {S : Finset G} {height : G →+ V}
    [Finite (planarTranslations S height)] :
    Nat.card (planarTranslations S height) ∣ S.card := by
  refine ⟨(S.image (QuotientAddGroup.mk : G → G ⧸ planarTranslations S height)).card, ?_⟩
  rw [← Centering.card_folded_mul_card_eq (H := planarTranslations S height)
    (fun t ht s hs => planarTranslations_subset ht s hs)]
  ring

/-! ## The fold is block triangular: the layer normal is untouched -/

/-- The change-of-basis matrix the in-plane reduction produces: two rows in the
plane and the unit vector `c` as the third row. -/
def planarBasis (p q r s : ℚ) : Matrix (Fin 3) (Fin 3) ℚ :=
  !![p, q, 0; r, s, 0; 0, 0, 1]

@[simp] theorem planarBasis_row_two (p q r s : ℚ) :
    planarBasis p q r s 2 = ![0, 0, 1] := by
  funext i
  fin_cases i <;> simp [planarBasis]

/-- The folded cell keeps the `c` vector of the input cell exactly: the third
row of `planarBasis * L` is the third row of `L`.  A layer's vacuum and its
thickness are therefore untouched by the fold. -/
theorem planarBasis_mul_row_two (p q r s : ℚ) (L : Matrix (Fin 3) (Fin 3) ℚ) :
    (planarBasis p q r s * L) 2 = L 2 := by
  funext j
  simp [planarBasis, Matrix.mul_apply, Fin.sum_univ_three]

/-- No atom changes height under the fold: a site whose coordinates in the
folded cell are `w` has, in the input cell, the same third coordinate `w 2`. -/
@[simp] theorem vecMul_planarBasis_apply_two (p q r s : ℚ) (w : Fin 3 → ℚ) :
    (Matrix.vecMul w (planarBasis p q r s)) 2 = w 2 := by
  simp [planarBasis, Matrix.vecMul, dotProduct, Fin.sum_univ_three]

/-- The index of the fold is read off the two in-plane rows alone. -/
@[simp] theorem det_planarBasis (p q r s : ℚ) :
    (planarBasis p q r s).det = p * s - q * r := by
  simp [planarBasis, Matrix.det_fin_three]

/-- The fold is invertible exactly when the two in-plane rows are independent,
which is what the implementation checks before using it. -/
theorem planarBasis_isUnit (p q r s : ℚ) (h : p * s - q * r ≠ 0) :
    IsUnit (planarBasis p q r s).det := by
  rw [det_planarBasis]
  exact isUnit_iff_ne_zero.mpr h

/-! ## Restoring the handedness of the reduced plane basis -/

/-- The Euclidean inner product of two plane vectors. -/
def dot2 (u v : Fin 2 → ℝ) : ℝ := u 0 * v 0 + u 1 * v 1

/-- The signed area of the cell two plane vectors span. -/
def det2 (u v : Fin 2 → ℝ) : ℝ := u 0 * v 1 - u 1 * v 0

/-- The Lagrange--Gauss reduction conditions on an ordered pair of plane
vectors: the first is the shorter, and the projection of the second onto it is
at most half of it.  Together these make the first vector a shortest vector of
the lattice and keep the enumeration over the plane small. -/
def Reduced2 (u v : Fin 2 → ℝ) : Prop :=
  dot2 u u ≤ dot2 v v ∧ 2 * |dot2 u v| ≤ dot2 u u

/-- Negating the second row leaves both lengths, and hence both reduction
conditions, exactly as they were. -/
theorem reduced2_neg_right {u v : Fin 2 → ℝ} (h : Reduced2 u v) :
    Reduced2 u (fun i => -v i) := by
  obtain ⟨hlen, hproj⟩ := h
  refine ⟨?_, ?_⟩
  · have : dot2 (fun i => -v i) (fun i => -v i) = dot2 v v := by simp only [dot2]; ring
    rw [this]; exact hlen
  · have : dot2 u (fun i => -v i) = -dot2 u v := by simp only [dot2]; ring
    rw [this, abs_neg]; exact hproj

/-- Negating the second row flips the sign of the signed area. -/
@[simp] theorem det2_neg_right (u v : Fin 2 → ℝ) :
    det2 u (fun i => -v i) = -det2 u v := by
  simp only [det2]; ring

/-- ...and so leaves the area of the cell unchanged. -/
@[simp] theorem abs_det2_neg_right (u v : Fin 2 → ℝ) :
    |det2 u (fun i => -v i)| = |det2 u v| := by
  rw [det2_neg_right, abs_neg]

/-- The fix the implementation applies is correct: if the reduction came out
left handed, negating the second row gives a right-handed basis of the *same*
lattice, of the same area, still Lagrange--Gauss reduced. -/
theorem right_handed_of_reduced2 {u v : Fin 2 → ℝ} (h : Reduced2 u v) (hneg : det2 u v < 0) :
    Reduced2 u (fun i => -v i) ∧ 0 < det2 u (fun i => -v i) ∧
      |det2 u (fun i => -v i)| = |det2 u v| :=
  ⟨reduced2_neg_right h, by rw [det2_neg_right]; linarith, abs_det2_neg_right u v⟩

end Cellstine.Planar
