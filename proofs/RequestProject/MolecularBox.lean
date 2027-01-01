import Mathlib
import RequestProject.ContactDistance

/-!
# The padded box an XYZ molecule is read into

`io/converters.py` reads a bare XYZ file — a list of Cartesian atoms with no
cell — into a periodic structure by putting the molecule in an orthorhombic
box: it takes the bounding box of the atoms, widens each edge to at least one
ångström, adds the requested vacuum, and shifts the molecule by half the vacuum
so that it sits centred in the padded box.

The question that matters physically is whether the number the user asks for is
a *guaranteed clearance*: after the conversion, is the molecule really that far
from its own periodic images?  It is.

* `Cellstine.bboxShift_mem_cell` — every atom lands strictly inside the box, so
  the direct coordinates the converter writes are in `(0, 1)` and no atom needs
  wrapping.
* `Cellstine.bbox_image_separation` — **the padding is a clearance**: any two
  atoms of the molecule, one of them in a different periodic image, are at
  least the requested vacuum apart.  The bound holds for every image, not just
  the neighbouring ones, and it does not depend on the shape of the molecule.

## Main results

* `Cellstine.bboxShift_mem_cell`
* `Cellstine.bbox_image_separation`
-/

namespace Cellstine

open Finset

variable {n : ℕ} {ι : Type*} [Fintype ι] [Nonempty ι]

/-! ### The bounding box of a molecule -/

/-- The lowest coordinate of the molecule along axis `i`. -/
noncomputable def bboxLow (p : ι → Fin n → ℝ) (i : Fin n) : ℝ :=
  Finset.univ.inf' Finset.univ_nonempty fun x => p x i

/-- The highest coordinate of the molecule along axis `i`. -/
noncomputable def bboxHigh (p : ι → Fin n → ℝ) (i : Fin n) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty fun x => p x i

/-- The extent of the molecule along axis `i`. -/
noncomputable def bboxExtent (p : ι → Fin n → ℝ) (i : Fin n) : ℝ :=
  bboxHigh p i - bboxLow p i

/-- The edge of the padded box along axis `i`: the extent, widened to at least
one, plus the requested vacuum. -/
noncomputable def bboxCell (p : ι → Fin n → ℝ) (vac : ℝ) (i : Fin n) : ℝ :=
  max (bboxExtent p i) 1 + vac

/-- The shifted position of atom `x`: the molecule is moved so that its lowest
atom along each axis sits half the vacuum away from the origin. -/
noncomputable def bboxShift (p : ι → Fin n → ℝ) (vac : ℝ) (x : ι) (i : Fin n) : ℝ :=
  p x i - bboxLow p i + vac / 2

theorem bboxLow_le (p : ι → Fin n → ℝ) (x : ι) (i : Fin n) : bboxLow p i ≤ p x i :=
  Finset.inf'_le _ (Finset.mem_univ x)

theorem le_bboxHigh (p : ι → Fin n → ℝ) (x : ι) (i : Fin n) : p x i ≤ bboxHigh p i :=
  Finset.le_sup' (fun x => p x i) (Finset.mem_univ x)

theorem bboxExtent_nonneg (p : ι → Fin n → ℝ) (i : Fin n) : 0 ≤ bboxExtent p i := by
  obtain ⟨x⟩ := ‹Nonempty ι›
  have := (bboxLow_le p x i).trans (le_bboxHigh p x i)
  simpa [bboxExtent] using this

theorem bboxCell_pos {vac : ℝ} (hvac : 0 ≤ vac) (p : ι → Fin n → ℝ) (i : Fin n) :
    0 < bboxCell p vac i := by
  have : (1:ℝ) ≤ max (bboxExtent p i) 1 := le_max_right _ _
  simp only [bboxCell]
  linarith

/-- The width of the molecule along an axis never exceeds the box edge less the
vacuum: that is exactly how the edge was chosen. -/
theorem abs_sub_le_bboxCell_sub (p : ι → Fin n → ℝ) (vac : ℝ) (x y : ι) (i : Fin n) :
    |p x i - p y i| ≤ bboxCell p vac i - vac := by
  have hx := bboxLow_le p x i
  have hy := bboxLow_le p y i
  have hx' := le_bboxHigh p x i
  have hy' := le_bboxHigh p y i
  have hle : max (bboxExtent p i) 1 ≥ bboxExtent p i := le_max_left _ _
  rw [abs_sub_le_iff]
  constructor <;> simp only [bboxCell, bboxExtent] at * <;> linarith

/-! ### Every atom lands inside the box -/

/-- The shifted molecule sits strictly inside the padded box, so the direct
coordinates the converter writes lie in `(0, 1)`. -/
theorem bboxShift_mem_cell {vac : ℝ} (hvac : 0 < vac) (p : ι → Fin n → ℝ) (x : ι) (i : Fin n) :
    0 < bboxShift p vac x i ∧ bboxShift p vac x i < bboxCell p vac i := by
  have hlow := bboxLow_le p x i
  have hhigh := le_bboxHigh p x i
  have hle : bboxExtent p i ≤ max (bboxExtent p i) 1 := le_max_left _ _
  constructor
  · simp only [bboxShift]
    linarith
  · simp only [bboxShift, bboxCell, bboxExtent] at *
    linarith

/-! ### The padding is a guaranteed clearance -/

/-- A single coordinate difference never exceeds the distance. -/
theorem abs_sub_apply_le_euclidDist (u v : Fin n → ℝ) (i : Fin n) :
    |u i - v i| ≤ euclidDist u v := by
  have hnn : ∀ j ∈ Finset.univ, 0 ≤ (u - v) j ^ 2 := fun _ _ => sq_nonneg _
  have hsingle : ((u - v) i) ^ 2 ≤ ∑ j, (u - v) j ^ 2 :=
    Finset.single_le_sum hnn (Finset.mem_univ i)
  have hsqrt : Real.sqrt (((u - v) i) ^ 2) ≤ Real.sqrt (∑ j, (u - v) j ^ 2) :=
    Real.sqrt_le_sqrt hsingle
  rwa [Real.sqrt_sq_eq_abs] at hsqrt

/-- **The requested vacuum is a real separation.**  In the padded box, an atom
of the molecule and an atom of any other periodic image of it are at least
`vac` apart — whatever the shape of the molecule, and for every image. -/
theorem bbox_image_separation {vac : ℝ} (hvac : 0 ≤ vac) (p : ι → Fin n → ℝ) (x y : ι)
    {k : Fin n → ℤ} (hk : k ≠ 0) :
    vac ≤ euclidDist (fun i => bboxShift p vac x i)
      (fun i => bboxShift p vac y i + (k i : ℝ) * bboxCell p vac i) := by
  obtain ⟨i, hi⟩ : ∃ i, k i ≠ 0 := by
    by_contra h
    push_neg at h
    exact hk (funext h)
  have hcell : 0 < bboxCell p vac i := bboxCell_pos hvac p i
  have hone : (1 : ℝ) ≤ |(k i : ℝ)| := by
    have : (1 : ℤ) ≤ |k i| := Int.one_le_abs (by omega)
    have h' : ((1 : ℤ) : ℝ) ≤ ((|k i| : ℤ) : ℝ) := by exact_mod_cast this
    simpa using h'
  have hbig : bboxCell p vac i ≤ |(k i : ℝ) * bboxCell p vac i| := by
    rw [abs_mul, abs_of_pos hcell]
    nlinarith
  have hsmall : |p x i - p y i| ≤ bboxCell p vac i - vac :=
    abs_sub_le_bboxCell_sub p vac x y i
  have hdiff : (fun i => bboxShift p vac x i) i
      - (fun i => bboxShift p vac y i + (k i : ℝ) * bboxCell p vac i) i
      = (p x i - p y i) - (k i : ℝ) * bboxCell p vac i := by
    simp only [bboxShift]
    ring
  have hlower : vac ≤ |(p x i - p y i) - (k i : ℝ) * bboxCell p vac i| := by
    have := abs_sub_abs_le_abs_sub ((k i : ℝ) * bboxCell p vac i) (p x i - p y i)
    have habs : |(p x i - p y i) - (k i : ℝ) * bboxCell p vac i|
        = |(k i : ℝ) * bboxCell p vac i - (p x i - p y i)| := by
      rw [abs_sub_comm]
    rw [habs]
    linarith
  calc vac ≤ |(p x i - p y i) - (k i : ℝ) * bboxCell p vac i| := hlower
    _ = |(fun i => bboxShift p vac x i) i
          - (fun i => bboxShift p vac y i + (k i : ℝ) * bboxCell p vac i) i| := by rw [hdiff]
    _ ≤ _ := abs_sub_apply_le_euclidDist (fun i => bboxShift p vac x i)
          (fun i => bboxShift p vac y i + (k i : ℝ) * bboxCell p vac i) i

end Cellstine
