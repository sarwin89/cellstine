import Mathlib
import RequestProject.PeriodicGeometry

/-!
# The vacuum gap of a slab, and how `core/vacuum.py` keeps it

A slab cell is periodic in every direction, so what separates a slab from its
own image along `c` is not the length of `c` but the *gap*: the height of the
cell measured along the surface normal, minus the span the atoms occupy along
that normal.  `core/vacuum.py` reports that gap, and restores it after atoms are
added by lengthening `c` along its own direction and translating the atoms
rigidly.  The statements below are what those two operations do.

## Main results

* `Cellstine.cellHeight_mul_area_eq_abs_det` — the height along the normal times
  the area of the `a`-`b` face is the volume of the cell, so the gap really is
  measured along the direction the plane-wave code sees.
* `Cellstine.occupiedSpan_levels_translate`, `Cellstine.vacuumGap_translate` — a
  rigid translation moves no atom relative to another and leaves the gap alone,
  which is why the fitting step may place the assembly anywhere in the cell.
* `Cellstine.cellHeight_smul` — lengthening `c` along its own direction scales
  the height and leaves the normal, and hence the span, untouched.
* `Cellstine.vacuumGap_fitCell` — the fitted cell has gap exactly
  `max (old gap) target`: a cell that already had enough vacuum is returned
  unchanged, and any other one comes out with exactly the requested gap.
* `Cellstine.fitScale_one_le` — `c` only ever grows, so no structure is
  compressed by the fit.
-/

namespace Cellstine

open Finset Matrix

/-! ## The surface normal, and the height of the cell along it -/

/-- The unit normal of the plane spanned by `a` and `b`. -/
noncomputable def planeNormal (a b : Fin 3 → ℝ) : Fin 3 → ℝ :=
  fun i => (a ⨯₃ b) i / euclidNorm (a ⨯₃ b)

/-- The height of the cell `a, b, c` measured along the normal of its `a`-`b`
face.  This -- not `‖c‖` -- is the quantity a vacuum gap is subtracted from. -/
noncomputable def cellHeight (a b c : Fin 3 → ℝ) : ℝ :=
  |∑ i, c i * planeNormal a b i|

lemma cellHeight_nonneg (a b c : Fin 3 → ℝ) : 0 ≤ cellHeight a b c := abs_nonneg _

/-- The normal does not depend on `c`, so lengthening `c` along its own
direction scales the height by the same factor. -/
theorem cellHeight_smul (a b c : Fin 3 → ℝ) {s : ℝ} (hs : 0 ≤ s) :
    cellHeight a b (s • c) = s * cellHeight a b c := by
  have hsum : ∑ i, (s • c) i * planeNormal a b i = s * ∑ i, c i * planeNormal a b i := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by simp [Pi.smul_apply, mul_assoc]
  rw [cellHeight, cellHeight, hsum, abs_mul, abs_of_nonneg hs]

/-- **The height along the normal is the volume divided by the area.**

`cellHeight a b c * ‖a ⨯₃ b‖ = |det ![a, b, c]|`, so the gap subtracted from the
height is measured along the direction perpendicular to the surface. -/
theorem cellHeight_mul_area_eq_abs_det (a b c : Fin 3 → ℝ) (h : a ⨯₃ b ≠ 0) :
    cellHeight a b c * euclidNorm (a ⨯₃ b) = |Matrix.det ![a, b, c]| := by
  have harea : 0 < euclidNorm (a ⨯₃ b) := by
    rcases lt_or_eq_of_le (euclidNorm_nonneg (a ⨯₃ b)) with hlt | heq
    · exact hlt
    · exfalso
      apply h
      funext i
      have hzero : ∑ j, (a ⨯₃ b) j ^ 2 = 0 := by
        have := heq.symm
        unfold euclidNorm at this
        have hnn : (0:ℝ) ≤ ∑ j, (a ⨯₃ b) j ^ 2 :=
          Finset.sum_nonneg fun _ _ => sq_nonneg _
        nlinarith [Real.sq_sqrt hnn, this]
      have := (Finset.sum_eq_zero_iff_of_nonneg
        (fun j (_ : j ∈ Finset.univ) => sq_nonneg ((a ⨯₃ b) j))).1 hzero i (Finset.mem_univ i)
      simpa [pow_eq_zero_iff] using this
  have hdot : ∑ i, c i * planeNormal a b i
      = (c ⬝ᵥ (a ⨯₃ b)) / euclidNorm (a ⨯₃ b) := by
    simp [planeNormal, dotProduct, Finset.sum_div, mul_div_assoc]
  have htriple : c ⬝ᵥ (a ⨯₃ b) = Matrix.det ![a, b, c] := by
    rw [triple_product_permutation c a b, triple_product_eq_det]
  rw [cellHeight, hdot, htriple, abs_div, abs_of_pos harea,
    div_mul_cancel₀ _ (ne_of_gt harea)]

/-! ## The span the atoms occupy, and the gap that is left -/

variable {ι : Type*} [Fintype ι]

/-- The distance between the lowest and the highest of a family of levels. -/
noncomputable def occupiedSpan (hι : (univ : Finset ι).Nonempty) (f : ι → ℝ) : ℝ :=
  univ.sup' hι f - univ.inf' hι f

lemma occupiedSpan_nonneg (hι : (univ : Finset ι).Nonempty) (f : ι → ℝ) :
    0 ≤ occupiedSpan hι f := by
  obtain ⟨i, hi⟩ := id hι
  have hle : univ.inf' hι f ≤ univ.sup' hι f :=
    le_trans (Finset.inf'_le f hi) (Finset.le_sup' f hi)
  simpa [occupiedSpan] using sub_nonneg.2 hle

/-- Shifting every level by the same amount leaves the span alone. -/
theorem occupiedSpan_add_const (hι : (univ : Finset ι).Nonempty) (f : ι → ℝ) (t : ℝ) :
    occupiedSpan hι (fun i => f i + t) = occupiedSpan hι f := by
  have hsup : univ.sup' hι (fun i => f i + t) = univ.sup' hι f + t :=
    (Finset.sup'_add univ f t hι).symm
  have hinf : univ.inf' hι (fun i => f i + t) = univ.inf' hι f + t := by
    refine le_antisymm ?_ ?_
    · obtain ⟨j, _, hj⟩ := Finset.exists_mem_eq_inf' hι f
      calc univ.inf' hι (fun i => f i + t) ≤ f j + t :=
            Finset.inf'_le (fun i => f i + t) (Finset.mem_univ j)
        _ = univ.inf' hι f + t := by rw [hj]
    · refine Finset.le_inf' hι _ fun i _ => ?_
      have := Finset.inf'_le f (Finset.mem_univ i)
      linarith
  simp [occupiedSpan, hsup, hinf]

/-- The level of every atom along the surface normal. -/
noncomputable def levels (a b : Fin 3 → ℝ) (p : ι → Fin 3 → ℝ) : ι → ℝ :=
  fun i => ∑ j, p i j * planeNormal a b j

omit [Fintype ι] in
/-- A rigid translation shifts every level by the same amount. -/
theorem levels_translate (a b : Fin 3 → ℝ) (p : ι → Fin 3 → ℝ) (v : Fin 3 → ℝ) (i : ι) :
    levels a b (fun k => p k + v) i = levels a b p i + ∑ j, v j * planeNormal a b j := by
  simp [levels, ← Finset.sum_add_distrib, add_mul]

/-- A rigid translation therefore leaves the occupied span alone. -/
theorem occupiedSpan_levels_translate (hι : (univ : Finset ι).Nonempty)
    (a b : Fin 3 → ℝ) (p : ι → Fin 3 → ℝ) (v : Fin 3 → ℝ) :
    occupiedSpan hι (levels a b fun k => p k + v) = occupiedSpan hι (levels a b p) := by
  have hfun : (levels a b fun k => p k + v)
      = fun i => levels a b p i + ∑ j, v j * planeNormal a b j := by
    funext i
    exact levels_translate a b p v i
  rw [hfun, occupiedSpan_add_const]

/-- A rigid translation moves no atom relative to another. -/
theorem euclidNorm_sub_translate (u v w : Fin 3 → ℝ) :
    euclidNorm ((u + w) - (v + w)) = euclidNorm (u - v) := by
  congr 1
  funext i
  simp

/-- The empty height between the atoms and their own periodic image. -/
noncomputable def vacuumGap (hι : (univ : Finset ι).Nonempty)
    (a b c : Fin 3 → ℝ) (p : ι → Fin 3 → ℝ) : ℝ :=
  cellHeight a b c - occupiedSpan hι (levels a b p)

/-- Translating the whole structure rigidly leaves the gap alone. -/
theorem vacuumGap_translate (hι : (univ : Finset ι).Nonempty)
    (a b c : Fin 3 → ℝ) (p : ι → Fin 3 → ℝ) (v : Fin 3 → ℝ) :
    vacuumGap hι a b c (fun k => p k + v) = vacuumGap hι a b c p := by
  rw [vacuumGap, vacuumGap, occupiedSpan_levels_translate]

/-! ## Fitting the cell to a requested gap -/

/-- The factor `core/vacuum.py` multiplies `c` by: enough to open the requested
gap, and never less than one, so the cell is never compressed. -/
noncomputable def fitScale (height span target : ℝ) : ℝ := max 1 ((span + target) / height)

lemma fitScale_one_le (height span target : ℝ) : 1 ≤ fitScale height span target :=
  le_max_left _ _

lemma fitScale_nonneg (height span target : ℝ) : 0 ≤ fitScale height span target :=
  le_trans zero_le_one (fitScale_one_le height span target)

/-- **The arithmetic of the fit.**  Scaling a cell of height `height` by
`fitScale` leaves a gap of exactly `max (height - span) target`. -/
theorem fitScale_mul_sub (height span target : ℝ) (hheight : 0 < height) :
    fitScale height span target * height - span = max (height - span) target := by
  rcases le_or_gt (span + target) height with hle | hlt
  · have hdiv : (span + target) / height ≤ 1 := (div_le_one hheight).2 hle
    have hscale : fitScale height span target = 1 := max_eq_left hdiv
    have hmax : max (height - span) target = height - span := max_eq_left (by linarith)
    rw [hscale, hmax, one_mul]
  · have hdiv : 1 < (span + target) / height := (one_lt_div hheight).2 hlt
    have hscale : fitScale height span target = (span + target) / height :=
      max_eq_right (le_of_lt hdiv)
    have hmax : max (height - span) target = target := max_eq_right (by linarith)
    rw [hscale, hmax, div_mul_cancel₀ _ (ne_of_gt hheight)]
    ring

/-- **The fitted cell has the requested gap.**

Lengthening `c` by `fitScale` -- along its own direction, so the normal and the
span are untouched -- leaves exactly `max (old gap) target` of vacuum: a cell
that already had more vacuum than was asked for is returned unchanged, and any
other one comes out with exactly the requested gap. -/
theorem vacuumGap_fitCell (hι : (univ : Finset ι).Nonempty)
    (a b c : Fin 3 → ℝ) (p : ι → Fin 3 → ℝ) (target : ℝ)
    (hheight : 0 < cellHeight a b c) :
    vacuumGap hι a b
        (fitScale (cellHeight a b c) (occupiedSpan hι (levels a b p)) target • c) p
      = max (vacuumGap hι a b c p) target := by
  set span := occupiedSpan hι (levels a b p) with hspan
  set height := cellHeight a b c with hheq
  rw [vacuumGap, cellHeight_smul a b c (fitScale_nonneg height span target), ← hspan, ← hheq,
    vacuumGap, ← hspan, ← hheq]
  exact fitScale_mul_sub height span target hheight

/-- In particular the fitted cell never has less vacuum than was asked for. -/
theorem le_vacuumGap_fitCell (hι : (univ : Finset ι).Nonempty)
    (a b c : Fin 3 → ℝ) (p : ι → Fin 3 → ℝ) (target : ℝ)
    (hheight : 0 < cellHeight a b c) :
    target ≤ vacuumGap hι a b
        (fitScale (cellHeight a b c) (occupiedSpan hι (levels a b p)) target • c) p := by
  rw [vacuumGap_fitCell hι a b c p target hheight]
  exact le_max_right _ _

/-- And it never has less vacuum than it started with. -/
theorem vacuumGap_le_fitCell (hι : (univ : Finset ι).Nonempty)
    (a b c : Fin 3 → ℝ) (p : ι → Fin 3 → ℝ) (target : ℝ)
    (hheight : 0 < cellHeight a b c) :
    vacuumGap hι a b c p ≤ vacuumGap hι a b
        (fitScale (cellHeight a b c) (occupiedSpan hι (levels a b p)) target • c) p := by
  rw [vacuumGap_fitCell hι a b c p target hheight]
  exact le_max_left _ _

end Cellstine
