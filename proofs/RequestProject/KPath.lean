import Mathlib
import RequestProject.ReciprocalMesh

/-!
# High-symmetry points and band paths

`core/kpath.py` derives the high-symmetry points of a Brillouin zone from the
symmetry of the lattice instead of looking them up.  A wavevector is carried in
fractional reciprocal coordinates, a crystal operation acts on it on the right by
an integer matrix, and the *little co-group* of `k` is the set of operations that
return `k` up to a reciprocal lattice vector.  The wavevectors sharing that group
form a stratum, whose dimension — the dimension of the space of vectors fixed by
the whole group — says whether `k` is an isolated point, sits on a symmetry line,
or lies in a mirror plane.  The search that finds the isolated points runs over
the grid of denominator `48`; the theorem below is why that grid misses nothing.

## Main results

* `Cellstine.card_smul_isIntegerVector` — **the search grid is exhaustive.**  If
  no nonzero vector is fixed by the whole little co-group, then `|L| k` is a
  reciprocal lattice vector: an isolated high-symmetry point has coordinates with
  denominator dividing the order of its own little co-group.
  `Cellstine.isIntegerVector_nsmul_of_dvd` turns that into the grid the code
  sweeps: an order dividing `48` puts the point on the grid of denominator `48`.
* `Cellstine.fixesModLattice_add_int`, `Cellstine.fixesModLattice_neg` — the
  little co-group is unchanged by moving `k` by a reciprocal lattice vector and
  by time reversal, so it may be read off any zone copy of the point.
* `Cellstine.fixesModLattice_add_fixed` — moving `k` along a vector the group
  fixes stays inside the stratum, which is what makes a stratum of dimension one
  a symmetry *line*.
* `Cellstine.pathPoint_zero`, `Cellstine.pathPoint_last`,
  `Cellstine.dist_pathPoint_succ`, `Cellstine.sum_dist_pathPoint` — a sampled
  segment starts and ends at its two points, its samples are evenly spaced, and
  their spacings add up to the length of the segment, which is the abscissa a
  band plot is drawn against.
* `Cellstine.vecMul_sub_eq` — that length is measured on the wavevectors, the
  fractional coordinates having been carried through the reciprocal basis.

The division count that meets a requested spacing is the same computation as for
a sampling mesh, and is covered by `Cellstine.mesh_spacing_le` and
`Cellstine.lt_mesh_spacing_of_pred` in `RequestProject/ReciprocalMesh.lean`.
`tests/test_kpath.py` checks all of this numerically.
-/

namespace Cellstine

open Matrix

variable {n : Type*} [Fintype n] [DecidableEq n]

/-! ### Reciprocal lattice vectors -/

/-- A vector of fractional reciprocal coordinates is a reciprocal *lattice*
vector exactly when all its coordinates are whole numbers. -/
def IsIntegerVector (v : n → ℝ) : Prop := ∀ i, ∃ m : ℤ, v i = (m : ℝ)

omit [Fintype n] [DecidableEq n] in
theorem IsIntegerVector.add {v w : n → ℝ} (hv : IsIntegerVector v) (hw : IsIntegerVector w) :
    IsIntegerVector (v + w) := by
  intro i
  obtain ⟨a, ha⟩ := hv i
  obtain ⟨b, hb⟩ := hw i
  exact ⟨a + b, by simp [ha, hb]⟩

omit [Fintype n] [DecidableEq n] in
theorem IsIntegerVector.neg {v : n → ℝ} (hv : IsIntegerVector v) : IsIntegerVector (-v) := by
  intro i
  obtain ⟨a, ha⟩ := hv i
  exact ⟨-a, by simp [ha]⟩

omit [Fintype n] [DecidableEq n] in
theorem IsIntegerVector.sub {v w : n → ℝ} (hv : IsIntegerVector v) (hw : IsIntegerVector w) :
    IsIntegerVector (v - w) := by
  simpa [sub_eq_add_neg] using hv.add hw.neg

omit [Fintype n] [DecidableEq n] in
theorem IsIntegerVector.sum {α : Type*} (s : Finset α) (f : α → n → ℝ)
    (hf : ∀ a ∈ s, IsIntegerVector (f a)) : IsIntegerVector (∑ a ∈ s, f a) := by
  classical
  induction s using Finset.induction with
  | empty => intro i; exact ⟨0, by simp⟩
  | insert a s ha ih =>
      rw [Finset.sum_insert ha]
      exact (hf a (Finset.mem_insert_self a s)).add
        (ih fun b hb => hf b (Finset.mem_insert_of_mem hb))

omit [Fintype n] [DecidableEq n] in
theorem IsIntegerVector.intSmul {v : n → ℝ} (hv : IsIntegerVector v) (m : ℤ) :
    IsIntegerVector ((m : ℝ) • v) := by
  intro i
  obtain ⟨a, ha⟩ := hv i
  exact ⟨m * a, by simp [ha]⟩

/-! ### The little co-group of a wavevector -/

/-- An operation, acting on fractional reciprocal coordinates on the right, is in
the little co-group of `k` when it returns `k` up to a reciprocal lattice
vector. -/
def FixesModLattice (k : n → ℝ) (M : Matrix n n ℝ) : Prop := IsIntegerVector (k ᵥ* M - k)

omit [DecidableEq n] in
/-- **The little co-group is a property of the zone point, not of the copy
chosen.**  Moving `k` by a reciprocal lattice vector changes nothing, provided
the operation is an integer matrix — which a crystal operation is. -/
theorem fixesModLattice_add_int {k t : n → ℝ} {M : Matrix n n ℝ}
    (hM : ∀ i j, ∃ m : ℤ, M i j = (m : ℝ)) (ht : IsIntegerVector t)
    (hk : FixesModLattice k M) : FixesModLattice (k + t) M := by
  have htM : IsIntegerVector (t ᵥ* M) := by
    intro j
    classical
    have hsum : ∀ i, ∃ m : ℤ, t i * M i j = (m : ℝ) := by
      intro i
      obtain ⟨a, ha⟩ := ht i
      obtain ⟨b, hb⟩ := hM i j
      exact ⟨a * b, by simp [ha, hb]⟩
    choose m hm using hsum
    refine ⟨∑ i, m i, ?_⟩
    simp only [vecMul, dotProduct]
    push_cast
    exact Finset.sum_congr rfl fun i _ => hm i
  have hexpand : (k + t) ᵥ* M - (k + t) = (k ᵥ* M - k) + (t ᵥ* M - t) := by
    rw [add_vecMul]
    abel
  rw [FixesModLattice, hexpand]
  exact hk.add (htM.sub ht)

omit [DecidableEq n] in
/-- **Time reversal leaves the little co-group alone**, so `k` and `-k` lie on
the same kind of stratum. -/
theorem fixesModLattice_neg {k : n → ℝ} {M : Matrix n n ℝ} (hk : FixesModLattice k M) :
    FixesModLattice (-k) M := by
  have hexpand : (-k) ᵥ* M - -k = -(k ᵥ* M - k) := by
    rw [neg_vecMul]
    abel
  rw [FixesModLattice, hexpand]
  exact hk.neg

omit [DecidableEq n] in
/-- **A stratum is an affine piece.**  Moving `k` along a vector that the
operation fixes does not leave the stratum, which is what makes a one-dimensional
stratum a symmetry line and a two-dimensional one a mirror plane. -/
theorem fixesModLattice_add_fixed {k v : n → ℝ} {M : Matrix n n ℝ} (hv : v ᵥ* M = v)
    (hk : FixesModLattice k M) : FixesModLattice (k + v) M := by
  have hexpand : (k + v) ᵥ* M - (k + v) = k ᵥ* M - k := by
    rw [add_vecMul, hv]
    abel
  rw [FixesModLattice, hexpand]
  exact hk

/-! ### Why a finite grid finds every isolated point -/

/-- **The denominator of an isolated high-symmetry point divides the order of its
little co-group.**  If the only vector fixed by every operation of the group is
zero — the stratum through `k` is zero-dimensional, an isolated point — then
`|L| k` is a reciprocal lattice vector.

The proof is the averaging argument the module docstring of `core/kpath.py`
gives: the sum `S` of the group is right invariant, so every `v ᵥ* S` is fixed
and hence zero, so `S` itself vanishes, and then `∑ (k ᵥ* M - k) = -|L| k` is a
sum of lattice vectors. -/
theorem card_smul_isIntegerVector {G : Type*} [Group G] [Fintype G]
    (rep : G →* Matrix n n ℝ)
    (hfix : ∀ v : n → ℝ, (∀ g : G, v ᵥ* rep g = v) → v = 0)
    (k : n → ℝ) (hk : ∀ g : G, FixesModLattice k (rep g)) :
    IsIntegerVector ((Fintype.card G : ℝ) • k) := by
  classical
  set S : Matrix n n ℝ := ∑ g : G, rep g with hSdef
  have hmulS : ∀ g₀ : G, S * rep g₀ = S := by
    intro g₀
    rw [hSdef, Finset.sum_mul]
    have hstep : ∀ g : G, rep g * rep g₀ = rep (g * g₀) := fun g => (rep.map_mul g g₀).symm
    simp_rw [hstep]
    exact Fintype.sum_bijective (· * g₀) (Group.mulRight_bijective g₀)
      (fun g => rep (g * g₀)) rep fun _ => rfl
  have hfixed : ∀ v : n → ℝ, ∀ g₀ : G, (v ᵥ* S) ᵥ* rep g₀ = v ᵥ* S := by
    intro v g₀
    rw [vecMul_vecMul, hmulS]
  have hzero : ∀ v : n → ℝ, v ᵥ* S = 0 := fun v => hfix _ (hfixed v)
  have hS : S = 0 := by
    refine Matrix.ext_of_single_vecMul fun i => ?_
    rw [hzero]
    simp
  have hvecSum : k ᵥ* S = ∑ g : G, k ᵥ* rep g := by
    rw [hSdef, Matrix.vecMul_sum]
  have hsum : ∑ _g : G, k = (Fintype.card G : ℝ) • k := by
    rw [Finset.sum_const, Finset.card_univ, ← Nat.cast_smul_eq_nsmul ℝ]
  have hsplit : ∑ g : G, (k ᵥ* rep g - k) = -((Fintype.card G : ℝ) • k) := by
    rw [Finset.sum_sub_distrib, ← hvecSum, hS, hsum]
    simp
  have hint : IsIntegerVector (∑ g : G, (k ᵥ* rep g - k)) :=
    IsIntegerVector.sum _ _ fun g _ => hk g
  rw [hsplit] at hint
  simpa using hint.neg

omit [Fintype n] [DecidableEq n] in
/-- **The grid of denominator `48` misses nothing** whose little co-group has an
order dividing `48`, which is the case for every crystallographic point group
with time reversal. -/
theorem isIntegerVector_nsmul_of_dvd {N c : ℕ} {k : n → ℝ} (hdvd : c ∣ N)
    (hk : IsIntegerVector ((c : ℝ) • k)) : IsIntegerVector ((N : ℝ) • k) := by
  obtain ⟨q, rfl⟩ := hdvd
  have : ((c * q : ℕ) : ℝ) • k = (q : ℝ) • ((c : ℝ) • k) := by
    rw [smul_smul]
    push_cast
    ring_nf
  rw [this]
  simpa using hk.intSmul (q : ℤ)

/-! ### Sampling a segment of the path -/

/-- The `j`-th of `m + 1` samples of the segment from `p` to `q`. -/
noncomputable def pathPoint {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V] (p q : V) (m j : ℕ) : V :=
  p + ((j : ℝ) / m) • (q - p)

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

@[simp] theorem pathPoint_zero (p q : V) (m : ℕ) : pathPoint p q m 0 = p := by
  simp [pathPoint]

theorem pathPoint_last (p q : V) {m : ℕ} (hm : 0 < m) : pathPoint p q m m = q := by
  have hm' : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hm.ne'
  simp [pathPoint, div_self hm']

/-- **The samples are evenly spaced**, `m` steps of `‖q - p‖ / m`. -/
theorem dist_pathPoint_succ (p q : V) {m : ℕ} (hm : 0 < m) (j : ℕ) :
    dist (pathPoint p q m (j + 1)) (pathPoint p q m j) = dist p q / m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hstep : (((j + 1 : ℕ)) : ℝ) / m - (j : ℝ) / m = 1 / m := by
    push_cast
    ring
  have hdiff : pathPoint p q m (j + 1) - pathPoint p q m j
      = ((((j + 1 : ℕ) : ℝ) / m) - ((j : ℝ) / m)) • (q - p) := by
    simp only [pathPoint, sub_smul]
    abel
  rw [dist_eq_norm, hdiff, hstep, norm_smul, Real.norm_eq_abs,
    abs_of_pos (by positivity : (0 : ℝ) < 1 / m), dist_eq_norm']
  ring

/-- **And they add up to the length of the segment**, which is why the abscissa
of the band plot is the distance travelled. -/
theorem sum_dist_pathPoint (p q : V) {m : ℕ} (hm : 0 < m) :
    ∑ j ∈ Finset.range m, dist (pathPoint p q m (j + 1)) (pathPoint p q m j) = dist p q := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  rw [Finset.sum_congr rfl fun j _ => dist_pathPoint_succ p q hm j]
  rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  field_simp

/-! ### Lengths are measured on the wavevectors -/

omit [DecidableEq n] in
/-- The reciprocal basis carries a difference of fractional coordinates to the
difference of the wavevectors, so a segment length may be computed either way. -/
theorem vecMul_sub_eq (k₁ k₂ : n → ℝ) (B : Matrix n n ℝ) :
    (k₁ - k₂) ᵥ* B = k₁ ᵥ* B - k₂ ᵥ* B := by
  rw [sub_vecMul]

omit [DecidableEq n] in
/-- Interpolating in fractional coordinates is interpolating in wavevectors. -/
theorem vecMul_interpolate (k₁ k₂ : n → ℝ) (B : Matrix n n ℝ) (t : ℝ) :
    (k₁ + t • (k₂ - k₁)) ᵥ* B = k₁ ᵥ* B + t • ((k₂ ᵥ* B) - (k₁ ᵥ* B)) := by
  rw [add_vecMul, smul_vecMul, sub_vecMul]

end Cellstine
