import Mathlib

/-!
# The mathematics behind `cellstine defect path`

`cellstine defect path START END --images N` writes the chain of structures a
nudged-elastic-band run starts from.  Three things have to be settled before the
chain means anything, and all three are settled here.

1. **Which atom of the final structure each atom of the initial one becomes.**
   The pairing is chosen to make the path shortest, which is a linear assignment
   problem; the solver in `core/pathway.py` returns *potentials* alongside the
   pairing, and `Cellstine.assignment_cost_le_of_dual_certificate` (and its
   species-aware form `Cellstine.assignment_cost_le_of_labelled_certificate`) is
   the theorem that turns those potentials into a proof of optimality.  Because
   the pairing is solved one species at a time, the labelled form is the one the
   code actually relies on.
2. **Which periodic image each atom travels to.**  Every atom takes its own
   shortest image; `Cellstine.sum_norm_sq_min_le` says that choosing each one
   separately already minimises the total, so the path really is the shortest
   one available.
3. **Where the intermediate images sit.**  They are placed on the straight line
   between the endpoints, at equal fractions of the way along.
   `Cellstine.pathImage_step_norm` and `Cellstine.pathImage_total_length` say
   that consecutive images are then exactly `‖d‖ / N` apart and that the chain
   is `‖d‖` long, and `Cellstine.norm_sub_le_chain_length` says that no other
   chain of images between the same endpoints is shorter.
-/

namespace Cellstine

open Finset

/-! ## The pairing of the atoms -/

section Assignment

variable {n : ℕ}

/-- A feasible dual that is tight on a pairing proves the pairing optimal.

`u i + v j ≤ c i j` for every pair makes `∑ u + ∑ v` a lower bound for the cost
of *any* pairing, and equality along `σ` says the bound is attained there.  This
is what the potentials returned by `cellstine.core.pathway.optimal_assignment`
certify, and `Assignment.certificate_error` is exactly how far the two
hypotheses below are from holding. -/
theorem assignment_cost_le_of_dual_certificate
    (c : Fin n → Fin n → ℝ) (u v : Fin n → ℝ) (σ τ : Equiv.Perm (Fin n))
    (hfeas : ∀ i j, u i + v j ≤ c i j)
    (htight : ∀ i, c i (σ i) = u i + v (σ i)) :
    ∑ i, c i (σ i) ≤ ∑ i, c i (τ i) := by
  have hsum : ∑ i, c i (σ i) = (∑ i, u i) + ∑ i, v i := by
    rw [Finset.sum_congr rfl fun i _ => htight i, Finset.sum_add_distrib,
      Equiv.sum_comp σ v]
  have hbound : (∑ i, u i) + ∑ i, v i ≤ ∑ i, c i (τ i) := by
    have h := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hfeas i (τ i)
    rwa [Finset.sum_add_distrib, Equiv.sum_comp τ v] at h
  exact hsum ▸ hbound

/-- The same certificate, when only pairs carrying the same label may be used.

Atoms may only be paired with atoms of their own species, so the pairing is
solved one species at a time and the potentials only satisfy the feasibility
inequality inside a species.  That is enough: among the pairings that respect
the labels, the certified one is still the cheapest.  Taking `L = Unit` recovers
`Cellstine.assignment_cost_le_of_dual_certificate`. -/
theorem assignment_cost_le_of_labelled_certificate {L : Type*}
    (lab : Fin n → L) (c : Fin n → Fin n → ℝ) (u v : Fin n → ℝ)
    (σ τ : Equiv.Perm (Fin n))
    (hfeas : ∀ i j, lab j = lab i → u i + v j ≤ c i j)
    (htight : ∀ i, c i (σ i) = u i + v (σ i))
    (hτ : ∀ i, lab (τ i) = lab i) :
    ∑ i, c i (σ i) ≤ ∑ i, c i (τ i) := by
  have hsum : ∑ i, c i (σ i) = (∑ i, u i) + ∑ i, v i := by
    rw [Finset.sum_congr rfl fun i _ => htight i, Finset.sum_add_distrib,
      Equiv.sum_comp σ v]
  have hbound : (∑ i, u i) + ∑ i, v i ≤ ∑ i, c i (τ i) := by
    have h := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hfeas i (τ i) (hτ i)
    rwa [Finset.sum_add_distrib, Equiv.sum_comp τ v] at h
  exact hsum ▸ hbound

end Assignment

/-! ## The choice of periodic image -/

section Images

variable {E : Type*} [NormedAddCommGroup E] {n : ℕ}

/-- Choosing the shortest image of every atom separately minimises the total.

`S i` is the set of periodic images of the displacement of atom `i` -- the
translates of one vector by the lattice -- and `m i` is the shortest of them,
which is what `minimum_image_displacements` returns.  The cost of a path is the
sum of the squared displacements, and this says the atom-by-atom choice is
already the joint minimum, so no other assignment of images gives a shorter
path. -/
theorem sum_norm_sq_min_le (S : Fin n → Set E) (m x : Fin n → E)
    (hmin : ∀ i, ∀ y ∈ S i, ‖m i‖ ≤ ‖y‖) (hx : ∀ i, x i ∈ S i) :
    ∑ i, ‖m i‖ ^ 2 ≤ ∑ i, ‖x i‖ ^ 2 :=
  Finset.sum_le_sum fun i _ =>
    pow_le_pow_left₀ (norm_nonneg _) (hmin i (x i) (hx i)) 2

end Images

/-! ## The chain of images -/

section Chain

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Image `k` of a chain of `N` steps from `x` to `x + d`. -/
noncomputable def pathImage (x d : E) (N k : ℕ) : E := x + ((k : ℝ) / (N : ℝ)) • d

@[simp] theorem pathImage_zero (x d : E) (N : ℕ) : pathImage x d N 0 = x := by
  simp [pathImage]

/-- The last image is the final structure. -/
@[simp] theorem pathImage_last (x d : E) {N : ℕ} (hN : N ≠ 0) :
    pathImage x d N N = x + d := by
  have : ((N : ℝ) / (N : ℝ)) = 1 := div_self (Nat.cast_ne_zero.mpr hN)
  simp [pathImage, this]

/-- Consecutive images are exactly `‖d‖ / N` apart: the chain is evenly spaced. -/
theorem pathImage_step_norm (x d : E) {N : ℕ} (hN : N ≠ 0) (k : ℕ) :
    ‖pathImage x d N (k + 1) - pathImage x d N k‖ = ‖d‖ / (N : ℝ) := by
  have hN' : (0 : ℝ) < (N : ℝ) := by
    exact_mod_cast Nat.pos_of_ne_zero hN
  have h : pathImage x d N (k + 1) - pathImage x d N k = ((N : ℝ)⁻¹) • d := by
    have hcast : (((k + 1 : ℕ)) : ℝ) = (k : ℝ) + 1 := by push_cast; ring
    simp only [pathImage, add_sub_add_left_eq_sub, ← sub_smul, hcast]
    congr 1
    field_simp
    ring
  rw [h, norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity), inv_mul_eq_div]

/-- The chain is exactly as long as the distance between its endpoints, so no
image is a detour. -/
theorem pathImage_total_length (x d : E) {N : ℕ} (hN : N ≠ 0) :
    ∑ k ∈ Finset.range N, ‖pathImage x d N (k + 1) - pathImage x d N k‖ = ‖d‖ := by
  have hN' : (0 : ℝ) < (N : ℝ) := by
    exact_mod_cast Nat.pos_of_ne_zero hN
  rw [Finset.sum_congr rfl fun k _ => pathImage_step_norm x d hN k]
  rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  field_simp

omit [NormedSpace ℝ E] in
/-- No chain of images between the same endpoints is shorter than the straight
one: the length of any chain is at least the distance between its ends. -/
theorem norm_sub_le_chain_length (y : ℕ → E) (N : ℕ) :
    ‖y N - y 0‖ ≤ ∑ k ∈ Finset.range N, ‖y (k + 1) - y k‖ := by
  have hsum : y N - y 0 = ∑ k ∈ Finset.range N, (y (k + 1) - y k) :=
    (Finset.sum_range_sub y N).symm
  rw [hsum]
  exact norm_sum_le _ _

end Chain

end Cellstine
