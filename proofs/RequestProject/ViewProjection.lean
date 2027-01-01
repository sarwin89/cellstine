import Mathlib
import RequestProject.ViewFrame

/-!
# What the plan view shows, and what it hides

`visualize/backends/matplotlib.py` draws a structure by rotating it into the
observation frame of `RequestProject/ViewFrame.lean` and then dropping the third
coordinate.  Two questions follow, and neither is answered by the frame being a
rotation.

* **What does the picture measure?**  The separation seen in the panel is the
  in-plane part of the true separation, so it is never larger than the true one
  and is equal to it exactly for two atoms at the same depth
  (`Cellstine.planarProj_dist_sq_add`, `Cellstine.planarProj_dist_le`,
  `Cellstine.planarProj_dist_eq_iff`).  A picture can therefore only *understate*
  how far apart two atoms are, which is the safe direction for reading a
  drawing.
* **What hides what?**  Two atoms fall on the same point of the panel exactly
  when the vector between them points along the direction of observation
  (`Cellstine.planarProj_eq_iff_smul`); then only the nearer one is visible, and
  the drawing order decides which that is.  The renderer draws one species at a
  time, so the order inside a species is invisible -- the markers are identical
  -- and only the order *between* species can be wrong.  Drawing the species in
  increasing order of their depth is correct whenever their depth ranges do not
  interleave, which is the case a picture of an adsorbate, an interface or a
  stack presents (`Cellstine.depth_lt_of_separated`,
  `Cellstine.drawn_later_of_separated`).

## Main results

* `Cellstine.planarProj_dist_sq_add` — Pythagoras: in-plane² + depth² = true².
* `Cellstine.planarProj_dist_le`, `Cellstine.planarProj_dist_eq_iff`
* `Cellstine.planarProj_eq_iff_smul` — the occlusion condition.
* `Cellstine.depth_lt_of_separated`, `Cellstine.drawn_later_of_separated` — a
  species whose atoms are all further away is drawn first, so it cannot cover a
  nearer one.
-/

namespace Cellstine

open Matrix

/-- The two coordinates of the panel: the position seen by an observer looking
along `n`. -/
def planarProj (u n x : Fin 3 → ℝ) : ℝ × ℝ := (u ⬝ᵥ x, crossProduct n u ⬝ᵥ x)

/-- The depth of an atom in the picture. -/
def viewDepth (n x : Fin 3 → ℝ) : ℝ := n ⬝ᵥ x

variable {u n x y : Fin 3 → ℝ}

theorem planarProj_sub (u n x y : Fin 3 → ℝ) :
    ((planarProj u n x).1 - (planarProj u n y).1,
        (planarProj u n x).2 - (planarProj u n y).2) = planarProj u n (x - y) := by
  simp [planarProj, dotProduct_sub]

theorem viewDepth_sub (n x y : Fin 3 → ℝ) :
    viewDepth n x - viewDepth n y = viewDepth n (x - y) := by
  simp [viewDepth, dotProduct_sub]

/-- Pythagoras in the picture: what the panel shows and the depth together make
up the true separation. -/
theorem planarProj_dist_sq_add (hu : u ⬝ᵥ u = 1) (hn : n ⬝ᵥ n = 1) (h : n ⬝ᵥ u = 0)
    (x y : Fin 3 → ℝ) :
    ((planarProj u n x).1 - (planarProj u n y).1) ^ 2
        + ((planarProj u n x).2 - (planarProj u n y).2) ^ 2
        + (viewDepth n x - viewDepth n y) ^ 2
      = (x - y) ⬝ᵥ (x - y) := by
  have hrot := viewFrame_preserves_dotProduct u n hu hn h (x - y) (x - y)
  have hexpand : (viewFrame u n *ᵥ (x - y)) ⬝ᵥ (viewFrame u n *ᵥ (x - y))
      = (u ⬝ᵥ (x - y)) ^ 2 + (crossProduct n u ⬝ᵥ (x - y)) ^ 2 + (n ⬝ᵥ (x - y)) ^ 2 := by
    simp [dotProduct, Fin.sum_univ_three, viewFrame, mulVec, Matrix.of_apply]
    ring
  have hgoal : ((planarProj u n x).1 - (planarProj u n y).1) ^ 2
      + ((planarProj u n x).2 - (planarProj u n y).2) ^ 2
      + (viewDepth n x - viewDepth n y) ^ 2
      = (u ⬝ᵥ (x - y)) ^ 2 + (crossProduct n u ⬝ᵥ (x - y)) ^ 2 + (n ⬝ᵥ (x - y)) ^ 2 := by
    simp [planarProj, viewDepth, dotProduct_sub]
  rw [hgoal, ← hexpand, hrot]

/-- The panel never exaggerates a separation. -/
theorem planarProj_dist_le (hu : u ⬝ᵥ u = 1) (hn : n ⬝ᵥ n = 1) (h : n ⬝ᵥ u = 0)
    (x y : Fin 3 → ℝ) :
    ((planarProj u n x).1 - (planarProj u n y).1) ^ 2
        + ((planarProj u n x).2 - (planarProj u n y).2) ^ 2
      ≤ (x - y) ⬝ᵥ (x - y) := by
  have := planarProj_dist_sq_add hu hn h x y
  nlinarith [sq_nonneg (viewDepth n x - viewDepth n y)]

/-- And it shows the true separation exactly for two atoms at the same depth. -/
theorem planarProj_dist_eq_iff (hu : u ⬝ᵥ u = 1) (hn : n ⬝ᵥ n = 1) (h : n ⬝ᵥ u = 0)
    (x y : Fin 3 → ℝ) :
    ((planarProj u n x).1 - (planarProj u n y).1) ^ 2
        + ((planarProj u n x).2 - (planarProj u n y).2) ^ 2
      = (x - y) ⬝ᵥ (x - y) ↔ viewDepth n x = viewDepth n y := by
  have hpy := planarProj_dist_sq_add hu hn h x y
  constructor
  · intro heq
    have hz : (viewDepth n x - viewDepth n y) ^ 2 = 0 := by linarith
    have := sq_eq_zero_iff.1 hz
    linarith
  · intro heq
    rw [heq] at hpy
    simpa using hpy

/-- Two atoms fall on the same point of the panel exactly when the vector
between them points along the direction of observation: this is when one hides
the other. -/
theorem planarProj_eq_iff_smul (hu : u ⬝ᵥ u = 1) (hn : n ⬝ᵥ n = 1) (h : n ⬝ᵥ u = 0)
    (x y : Fin 3 → ℝ) :
    planarProj u n x = planarProj u n y ↔ x - y = (viewDepth n x - viewDepth n y) • n := by
  have hun : u ⬝ᵥ n = 0 := by rw [dotProduct_comm]; exact h
  have hcn : crossProduct n u ⬝ᵥ n = 0 := by
    rw [dotProduct_comm]
    exact dot_self_cross n u
  have hcd : n ⬝ᵥ (x - y) = viewDepth n x - viewDepth n y := by
    rw [viewDepth_sub]
    rfl
  constructor
  · intro heq
    -- the difference has no in-plane part, and the frame is invertible
    have hux : u ⬝ᵥ x = u ⬝ᵥ y := congrArg Prod.fst heq
    have hcx : crossProduct n u ⬝ᵥ x = crossProduct n u ⬝ᵥ y := congrArg Prod.snd heq
    have h1 : u ⬝ᵥ (x - y) = 0 := by rw [dotProduct_sub, hux, sub_self]
    have h2 : crossProduct n u ⬝ᵥ (x - y) = 0 := by rw [dotProduct_sub, hcx, sub_self]
    have hEq : viewFrame u n *ᵥ (x - y)
        = viewFrame u n *ᵥ ((viewDepth n x - viewDepth n y) • n) := by
      funext i
      fin_cases i
      · show u ⬝ᵥ (x - y) = u ⬝ᵥ ((viewDepth n x - viewDepth n y) • n)
        rw [h1, dotProduct_smul, smul_eq_mul, hun, mul_zero]
      · show crossProduct n u ⬝ᵥ (x - y)
            = crossProduct n u ⬝ᵥ ((viewDepth n x - viewDepth n y) • n)
        rw [h2, dotProduct_smul, smul_eq_mul, hcn, mul_zero]
      · show n ⬝ᵥ (x - y) = n ⬝ᵥ ((viewDepth n x - viewDepth n y) • n)
        rw [hcd, dotProduct_smul, smul_eq_mul, hn, mul_one]
    have hinv : ∀ z : Fin 3 → ℝ, (viewFrame u n)ᵀ *ᵥ (viewFrame u n *ᵥ z) = z := by
      intro z
      rw [mulVec_mulVec, viewFrame_transpose_mul u n hu hn h, one_mulVec]
    calc x - y = (viewFrame u n)ᵀ *ᵥ (viewFrame u n *ᵥ (x - y)) := (hinv _).symm
      _ = (viewFrame u n)ᵀ *ᵥ (viewFrame u n *ᵥ ((viewDepth n x - viewDepth n y) • n)) := by
          rw [hEq]
      _ = (viewDepth n x - viewDepth n y) • n := hinv _
  · intro heq
    have h1 : u ⬝ᵥ (x - y) = 0 := by
      rw [heq, dotProduct_smul, smul_eq_mul, hun, mul_zero]
    have h2 : crossProduct n u ⬝ᵥ (x - y) = 0 := by
      rw [heq, dotProduct_smul, smul_eq_mul, hcn, mul_zero]
    have hp1 : (planarProj u n x).1 = (planarProj u n y).1 := by
      have hd1 : u ⬝ᵥ x - u ⬝ᵥ y = 0 := by rw [← dotProduct_sub]; exact h1
      show u ⬝ᵥ x = u ⬝ᵥ y
      linarith
    have hp2 : (planarProj u n x).2 = (planarProj u n y).2 := by
      have hd2 : crossProduct n u ⬝ᵥ x - crossProduct n u ⬝ᵥ y = 0 := by
        rw [← dotProduct_sub]; exact h2
      show crossProduct n u ⬝ᵥ x = crossProduct n u ⬝ᵥ y
      linarith
    exact Prod.ext hp1 hp2

/-! ## The drawing order between species -/

/-- Two groups of atoms whose depths do not interleave: every atom of the first
is strictly further from the observer than every atom of the second. -/
theorem depth_lt_of_separated {A B : Finset (Fin 3 → ℝ)} (hA : A.Nonempty) (hB : B.Nonempty)
    (hsep : A.sup' hA (viewDepth n) < B.inf' hB (viewDepth n))
    {a b : Fin 3 → ℝ} (ha : a ∈ A) (hb : b ∈ B) : viewDepth n a < viewDepth n b :=
  lt_of_le_of_lt (Finset.le_sup' _ ha) (lt_of_lt_of_le hsep (Finset.inf'_le _ hb))

/-- So ordering the species by their greatest depth draws the further one first,
and no atom of it can cover a nearer atom of the other. -/
theorem drawn_later_of_separated {A B : Finset (Fin 3 → ℝ)} (hA : A.Nonempty) (hB : B.Nonempty)
    (hsep : A.sup' hA (viewDepth n) < B.inf' hB (viewDepth n)) :
    A.sup' hA (viewDepth n) < B.sup' hB (viewDepth n) ∧
      ∀ a ∈ A, ∀ b ∈ B, viewDepth n a < viewDepth n b := by
  obtain ⟨b₀, hb₀, hval⟩ := Finset.exists_mem_eq_inf' hB (viewDepth n)
  refine ⟨lt_of_lt_of_le hsep ?_, fun a ha b hb => depth_lt_of_separated hA hB hsep ha hb⟩
  rw [hval]
  exact Finset.le_sup' _ hb₀

end Cellstine
