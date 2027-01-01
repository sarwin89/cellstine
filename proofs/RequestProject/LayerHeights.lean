import Mathlib
import RequestProject.VacuumGap

/-!
# Which way is up: the height of an atom above the `a`-`b` plane

The layers of a slab are planes parallel to `a` and `b`, so the coordinate that
tells one layer from the next is the projection onto the surface normal, and
not the Cartesian `z` that `core/layers.py`, `interface/surface/stacking.py`
and `adsorbate/placement/operations.py` used to read.  The two agree exactly for
the orientation every CELLSTINE stage writes -- `a` along `x`, `b` in the `xy`
plane -- and disagree for every other orientation of the same structure.

There is a second choice to make.  The normal `a ⨯₃ b` changes sign when the
in-plane basis is changed, for instance by exchanging `a` and `b`, which renames
the basis without moving an atom.  `core/vacuum.py` therefore orients the normal
along `+c`, from the bottom of the cell to its top, which is what a POSCAR
means; the results below are that this choice is the one that makes the reading
independent of the basis.

## Main results

* `Cellstine.orientedNormal_basis_change` — any unimodular change of the
  in-plane basis leaves the oriented normal exactly as it was; in particular
  `Cellstine.orientedNormal_swap`, exchanging `a` and `b` -- which turns a
  right-handed cell into a left-handed one -- does not turn the slab over.
* `Cellstine.layerHeight_basis_change` — hence no atom changes height, so the
  layers come out in the same order.
* `Cellstine.layerHeight_fractional` — the height of an atom is its third
  fractional coordinate times the height of the cell: it depends on neither of
  the in-plane coordinates, which is what makes a layer a layer, and it is a
  rigid-motion invariant, since both factors are.
* `Cellstine.layerHeight_lt_layerHeight` — and it grows with that coordinate,
  so reading the atoms by increasing height reads the cell from its bottom
  upwards.
-/

namespace Cellstine

open Matrix

/-! ## The oriented normal -/

/-- The unit normal of the `a`-`b` plane, oriented along `+c`. -/
noncomputable def orientedNormal (a b c : Fin 3 → ℝ) : Fin 3 → ℝ :=
  if 0 ≤ c ⬝ᵥ (a ⨯₃ b) then planeNormal a b else -planeNormal a b

/-- The height of a point above the `a`-`b` plane, measured along the oriented
normal.  This is `core.vacuum.normal_heights`. -/
noncomputable def layerHeight (a b c p : Fin 3 → ℝ) : ℝ := p ⬝ᵥ orientedNormal a b c

/-! ## A change of the in-plane basis -/

/-- The cross product of two combinations of `a` and `b` is the determinant of
the combination times `a ⨯₃ b`. -/
theorem crossProduct_comb (a b : Fin 3 → ℝ) (p q r s : ℝ) :
    (p • a + q • b) ⨯₃ (r • a + s • b) = (p * s - q * r) • (a ⨯₃ b) := by
  funext i
  fin_cases i <;>
    simp [crossProduct, Pi.smul_apply, Pi.add_apply, smul_eq_mul] <;> ring

lemma euclidNorm_smul (t : ℝ) (v : Fin 3 → ℝ) : euclidNorm (t • v) = |t| * euclidNorm v := by
  have : ∑ i, (t • v) i ^ 2 = t ^ 2 * ∑ i, v i ^ 2 := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by simp [Pi.smul_apply, mul_pow]
  rw [euclidNorm, euclidNorm, this, Real.sqrt_mul (sq_nonneg t), Real.sqrt_sq_eq_abs]

/-- The oriented normal of `(p a + q b, r a + s b, c)` is that of `(a, b, c)`
whenever the in-plane change of basis is invertible: a positive determinant
leaves `a ⨯₃ b` pointing the same way, and a negative one flips both the normal
and the sign test that orients it. -/
theorem orientedNormal_basis_change (a b c : Fin 3 → ℝ) {p q r s : ℝ}
    (hdet : p * s - q * r ≠ 0) (hc : c ⬝ᵥ (a ⨯₃ b) ≠ 0) :
    orientedNormal (p • a + q • b) (r • a + s • b) c = orientedNormal a b c := by
  set d := p * s - q * r with hd
  have hcross : (p • a + q • b) ⨯₃ (r • a + s • b) = d • (a ⨯₃ b) := crossProduct_comb a b p q r s
  have hnorm : euclidNorm (d • (a ⨯₃ b)) = |d| * euclidNorm (a ⨯₃ b) := euclidNorm_smul d _
  have habs : |d| ≠ 0 := abs_ne_zero.2 hdet
  have hplane : planeNormal (p • a + q • b) (r • a + s • b)
      = (d / |d|) • planeNormal a b := by
    funext i
    simp only [planeNormal, hcross, hnorm, Pi.smul_apply, smul_eq_mul]
    field_simp
  have hdotd : c ⬝ᵥ (d • (a ⨯₃ b)) = d * (c ⬝ᵥ (a ⨯₃ b)) := by
    simp [dotProduct, Finset.mul_sum, Pi.smul_apply]
    exact Finset.sum_congr rfl fun i _ => by ring
  rcases lt_trichotomy d 0 with hneg | hzero | hpos
  · have hsign : d / |d| = -1 := by
      rw [abs_of_neg hneg]; field_simp
    have hflip : (0 ≤ c ⬝ᵥ ((p • a + q • b) ⨯₃ (r • a + s • b))) ↔ ¬ (0 ≤ c ⬝ᵥ (a ⨯₃ b)) := by
      rw [hcross, hdotd]
      constructor
      · intro h hpos'
        rcases lt_or_eq_of_le hpos' with hlt | heq
        · nlinarith
        · exact hc heq.symm
      · intro h
        have : c ⬝ᵥ (a ⨯₃ b) < 0 := lt_of_not_ge h
        nlinarith
    by_cases hcase : 0 ≤ c ⬝ᵥ (a ⨯₃ b)
    · have hnot : ¬ (0 ≤ c ⬝ᵥ ((p • a + q • b) ⨯₃ (r • a + s • b))) := by
        intro h; exact (hflip.1 h) hcase
      simp only [orientedNormal, if_neg hnot, if_pos hcase, hplane, hsign]
      funext i; simp
    · have hyes : 0 ≤ c ⬝ᵥ ((p • a + q • b) ⨯₃ (r • a + s • b)) := hflip.2 hcase
      simp only [orientedNormal, if_pos hyes, if_neg hcase, hplane, hsign]
      funext i; simp
  · exact absurd hzero hdet
  · have hsign : d / |d| = 1 := by
      rw [abs_of_pos hpos]; field_simp
    have hsame : (0 ≤ c ⬝ᵥ ((p • a + q • b) ⨯₃ (r • a + s • b))) ↔ (0 ≤ c ⬝ᵥ (a ⨯₃ b)) := by
      rw [hcross, hdotd]
      constructor
      · intro h; nlinarith [h]
      · intro h; nlinarith [h]
    by_cases hcase : 0 ≤ c ⬝ᵥ (a ⨯₃ b)
    · simp only [orientedNormal, if_pos (hsame.2 hcase), if_pos hcase, hplane, hsign]
      funext i; simp
    · have hnot : ¬ (0 ≤ c ⬝ᵥ ((p • a + q • b) ⨯₃ (r • a + s • b))) := fun h => hcase (hsame.1 h)
      simp only [orientedNormal, if_neg hnot, if_neg hcase, hplane, hsign]
      funext i; simp

/-- **Exchanging `a` and `b` does not turn the slab over.**  The swap makes a
right-handed cell left-handed and flips `a ⨯₃ b`, but the oriented normal, and
so every layer height, is unchanged. -/
theorem orientedNormal_swap (a b c : Fin 3 → ℝ) (hc : c ⬝ᵥ (a ⨯₃ b) ≠ 0) :
    orientedNormal b a c = orientedNormal a b c := by
  have h := orientedNormal_basis_change a b c (p := 0) (q := 1) (r := 1) (s := 0)
    (by norm_num) hc
  simpa using h

/-- No atom changes height under a change of the in-plane basis. -/
theorem layerHeight_basis_change (a b c x : Fin 3 → ℝ) {p q r s : ℝ}
    (hdet : p * s - q * r ≠ 0) (hc : c ⬝ᵥ (a ⨯₃ b) ≠ 0) :
    layerHeight (p • a + q • b) (r • a + s • b) c x = layerHeight a b c x := by
  rw [layerHeight, layerHeight, orientedNormal_basis_change a b c hdet hc]

/-! ## Heights read the cell from the bottom upwards -/

lemma dotProduct_orientedNormal_self (a b c : Fin 3 → ℝ) :
    c ⬝ᵥ orientedNormal a b c = cellHeight a b c := by
  have hdot : c ⬝ᵥ planeNormal a b = ∑ i, c i * planeNormal a b i := rfl
  have hsign : (0 ≤ c ⬝ᵥ (a ⨯₃ b)) ↔ (0 ≤ ∑ i, c i * planeNormal a b i) := by
    have hnn : 0 ≤ euclidNorm (a ⨯₃ b) := euclidNorm_nonneg _
    have hval : ∑ i, c i * planeNormal a b i
        = (c ⬝ᵥ (a ⨯₃ b)) / euclidNorm (a ⨯₃ b) := by
      simp [planeNormal, dotProduct, Finset.sum_div, mul_div_assoc]
    rcases eq_or_lt_of_le hnn with hzero | hpos
    · have hcross : (a ⨯₃ b) = 0 := euclidNorm_eq_zero_iff.1 hzero.symm
      simp [hval, hcross]
    · rw [hval, le_div_iff₀ hpos, zero_mul]
  unfold orientedNormal cellHeight
  by_cases hcase : 0 ≤ c ⬝ᵥ (a ⨯₃ b)
  · rw [if_pos hcase, hdot, abs_of_nonneg (hsign.1 hcase)]
  · rw [if_neg hcase]
    have hneg : ¬ (0 ≤ ∑ i, c i * planeNormal a b i) := fun h => hcase (hsign.2 h)
    have : c ⬝ᵥ (-planeNormal a b) = -(∑ i, c i * planeNormal a b i) := by
      simp [dotProduct, ← Finset.sum_neg_distrib]
    rw [this, abs_of_neg (lt_of_not_ge hneg)]

lemma dotProduct_orientedNormal_left (a b c : Fin 3 → ℝ) : a ⬝ᵥ orientedNormal a b c = 0 := by
  have hself : a ⬝ᵥ (a ⨯₃ b) = 0 := by
    simp [dotProduct, crossProduct, Fin.sum_univ_three]; ring
  have hplane : a ⬝ᵥ planeNormal a b = 0 := by
    have : a ⬝ᵥ planeNormal a b = (a ⬝ᵥ (a ⨯₃ b)) / euclidNorm (a ⨯₃ b) := by
      simp [planeNormal, dotProduct, Finset.sum_div, mul_div_assoc]
    rw [this, hself, zero_div]
  unfold orientedNormal
  by_cases hcase : 0 ≤ c ⬝ᵥ (a ⨯₃ b)
  · rw [if_pos hcase]; exact hplane
  · rw [if_neg hcase, dotProduct_neg, hplane, neg_zero]

lemma dotProduct_orientedNormal_right (a b c : Fin 3 → ℝ) : b ⬝ᵥ orientedNormal a b c = 0 := by
  have hself : b ⬝ᵥ (a ⨯₃ b) = 0 := by
    simp [dotProduct, crossProduct, Fin.sum_univ_three]; ring
  have hplane : b ⬝ᵥ planeNormal a b = 0 := by
    have : b ⬝ᵥ planeNormal a b = (b ⬝ᵥ (a ⨯₃ b)) / euclidNorm (a ⨯₃ b) := by
      simp [planeNormal, dotProduct, Finset.sum_div, mul_div_assoc]
    rw [this, hself, zero_div]
  unfold orientedNormal
  by_cases hcase : 0 ≤ c ⬝ᵥ (a ⨯₃ b)
  · rw [if_pos hcase]; exact hplane
  · rw [if_neg hcase, dotProduct_neg, hplane, neg_zero]

/-- **A layer is a plane of constant third fractional coordinate.**

The height of the atom at fractional coordinates `(u, v, w)` is `w` times the
height of the cell: the in-plane coordinates do not enter, so atoms of one layer
share a height whatever the shape of the cell, and both factors are rigid-motion
invariants, so rotating the structure and its cell together changes nothing. -/
theorem layerHeight_fractional (a b c : Fin 3 → ℝ) (u v w : ℝ) :
    layerHeight a b c (u • a + v • b + w • c) = w * cellHeight a b c := by
  have hlin : (u • a + v • b + w • c) ⬝ᵥ orientedNormal a b c
      = u * (a ⬝ᵥ orientedNormal a b c) + v * (b ⬝ᵥ orientedNormal a b c)
        + w * (c ⬝ᵥ orientedNormal a b c) := by
    simp [dotProduct, Finset.mul_sum, ← Finset.sum_add_distrib, add_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [layerHeight, hlin, dotProduct_orientedNormal_left, dotProduct_orientedNormal_right,
    dotProduct_orientedNormal_self]
  ring

/-- **Heights read the cell from its bottom to its top.**  An atom deeper in the
cell has a smaller height, whichever way round the basis is written. -/
theorem layerHeight_lt_layerHeight (a b c : Fin 3 → ℝ) (u v u' v' : ℝ) {w w' : ℝ}
    (hheight : 0 < cellHeight a b c) (hlt : w < w') :
    layerHeight a b c (u • a + v • b + w • c) < layerHeight a b c (u' • a + v' • b + w' • c) := by
  rw [layerHeight_fractional, layerHeight_fractional]
  exact mul_lt_mul_of_pos_right hlt hheight

end Cellstine
