import Mathlib
import RequestProject.CoincidenceIndex

/-!
# Reciprocal lattices and Brillouin-zone sampling meshes

`symmetry kpoints` writes a sampling mesh for a cell: it builds the reciprocal
basis, divides each reciprocal axis into `n_i` steps, and folds the resulting
points into orbits under the rotations of the space group together with time
reversal, reporting one point per orbit with the orbit size as its weight.  The
statements below are the mathematics that step relies on, and they are what
`core/reciprocal.py` and `tests/test_reciprocal.py` check numerically.

## Main results

* `Cellstine.mul_reciprocalBasis_transpose` — the reciprocal basis is dual to the
  cell, `a_i . b_j = 2 π δ_ij`, and `Cellstine.reciprocalBasis_reciprocalBasis`
  — taking it twice returns the cell.
* `Cellstine.reciprocalBasis_supercell` — a supercell `M A` has the reciprocal
  basis `M⁻ᵀ B`, and `Cellstine.reciprocal_mem_supercell_lattice` — its
  reciprocal lattice therefore *contains* the reciprocal lattice of the cell.
* `Cellstine.fold_index_eq_natAbs_det` — with index `|det M|`, so that is how
  many primitive-cell wavevectors fold onto one supercell wavevector, and also
  how many points a `Γ`-centred mesh of divisions `M` carries
  (`Cellstine.mesh_card_eq_prod`).
* `Cellstine.dotProduct_vecMul_inv_mulVec` — a symmetry acts on fractional
  reciprocal coordinates by `k ↦ k W⁻¹`, which is exactly the map that leaves
  the plane-wave phase `k · x` alone.
* `Cellstine.meshSet_vecMul_mem`, `Cellstine.meshSet_neg_mem` — a mesh with equal
  divisions is invariant under every integer rotation and under time reversal,
  so both may be used to reduce it, and `Cellstine.meshEquiv_of_unimodular` — a
  unimodular rotation permutes the mesh.
* `Cellstine.sum_orbit_card_eq_card` — the reported weights are exact orbit
  sizes, and they add up to the size of the unreduced mesh.
* `Cellstine.mesh_spacing_le` and `Cellstine.lt_mesh_spacing_of_pred` — dividing
  an axis of length `L` into `⌈L / s⌉` steps meets the requested spacing `s`,
  and no coarser division does.
* `Cellstine.dist_meshPoint_succ` — the step between neighbouring mesh points
  along an axis is `‖b_i‖ / n_i`.
-/

namespace Cellstine

open Matrix

/-! ### The reciprocal basis -/

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- The reciprocal basis of a row lattice, in the convention of plane-wave
codes: `reciprocalBasis A = 2 π (A⁻¹)ᵀ`, whose rows `b_j` satisfy
`a_i ⬝ b_j = 2 π δ_ij`. -/
noncomputable def reciprocalBasis (A : Matrix n n ℝ) : Matrix n n ℝ :=
  (2 * Real.pi) • (A⁻¹)ᵀ

/-- **Duality.**  The cell and its reciprocal basis pair to `2 π` times the
identity, which is the defining property `a_i ⬝ b_j = 2 π δ_ij`. -/
theorem mul_reciprocalBasis_transpose (A : Matrix n n ℝ) (hA : IsUnit A.det) :
    A * (reciprocalBasis A)ᵀ = (2 * Real.pi) • (1 : Matrix n n ℝ) := by
  unfold reciprocalBasis
  rw [transpose_smul, transpose_transpose, Matrix.mul_smul, Matrix.mul_nonsing_inv A hA]

/-- The reciprocal basis of a cell is nonsingular whenever the cell is. -/
theorem isUnit_det_reciprocalBasis (A : Matrix n n ℝ) (hA : IsUnit A.det) :
    IsUnit (reciprocalBasis A).det := by
  have hpi : (2 * Real.pi) ≠ 0 := by positivity
  have hinv : IsUnit (A⁻¹).det := by
    rw [Matrix.det_nonsing_inv]
    exact isUnit_ringInverse.mpr hA
  unfold reciprocalBasis
  rw [Matrix.det_smul, det_transpose]
  exact (isUnit_iff_ne_zero.2 (pow_ne_zero _ hpi)).mul hinv

/-- **The reciprocal of the reciprocal is the cell.**  This is why a mesh can be
described either in the cell or in its reciprocal basis. -/
theorem reciprocalBasis_reciprocalBasis (A : Matrix n n ℝ) (hA : IsUnit A.det) :
    reciprocalBasis (reciprocalBasis A) = A := by
  have hpi : (2 * Real.pi) ≠ 0 := by positivity
  have hinv : IsUnit ((A⁻¹)ᵀ).det := by
    rw [det_transpose, Matrix.det_nonsing_inv]
    exact isUnit_ringInverse.mpr hA
  have hsmul : ((2 * Real.pi) • (A⁻¹)ᵀ)⁻¹ = (2 * Real.pi)⁻¹ • ((A⁻¹)ᵀ)⁻¹ := by
    simpa [Units.smul_def] using Matrix.inv_smul' (A := (A⁻¹)ᵀ) (Units.mk0 _ hpi) hinv
  unfold reciprocalBasis
  rw [hsmul, transpose_smul, Matrix.transpose_nonsing_inv, transpose_transpose,
    Matrix.nonsing_inv_nonsing_inv A hA, smul_smul]
  rw [mul_inv_cancel₀ hpi, one_smul]

/-- **A supercell has a finer reciprocal basis.**  Repeating the cell by an
integer matrix `M` shrinks the Brillouin zone by `|det M|`, and the new
reciprocal rows are `M⁻ᵀ` times the old ones. -/
theorem reciprocalBasis_supercell (M A : Matrix n n ℝ) :
    reciprocalBasis (M * A) = (M⁻¹)ᵀ * reciprocalBasis A := by
  unfold reciprocalBasis
  rw [Matrix.mul_inv_rev _ _, transpose_mul, Matrix.mul_smul]

/-- **The reciprocal lattice of a supercell contains the reciprocal lattice of
the cell.**  Every wavevector of the cell is a wavevector of the supercell: it
is the folding relation that lets a supercell be sampled more coarsely. -/
theorem reciprocal_mem_supercell_lattice (M : Matrix n n ℤ) (A : Matrix n n ℝ)
    (hM : IsUnit (M.map (Int.cast : ℤ → ℝ)).det) (v : n → ℤ) :
    (fun i => ((v i : ℝ))) ᵥ* reciprocalBasis A
      = (fun i => (((v ᵥ* Mᵀ) i : ℤ) : ℝ))
          ᵥ* reciprocalBasis ((M.map (Int.cast : ℤ → ℝ)) * A) := by
  classical
  set Mr : Matrix n n ℝ := M.map (Int.cast : ℤ → ℝ) with hMr
  have hcast : (fun i => (((v ᵥ* Mᵀ) i : ℤ) : ℝ)) = (fun i => ((v i : ℝ))) ᵥ* Mrᵀ := by
    funext i
    simp [hMr, vecMul, dotProduct, Matrix.map_apply, Matrix.transpose_apply]
  rw [reciprocalBasis_supercell Mr A, hcast, vecMul_vecMul, ← Matrix.mul_assoc,
    ← Matrix.transpose_mul, Matrix.nonsing_inv_mul _ hM, Matrix.transpose_one, Matrix.one_mul]

/-- **The folding index.**  A supercell built with the integer matrix `M`
carries `|det M|` wavevectors of the cell in each of its own, which is the same
count as the number of points of a `Γ`-centred mesh with divisions `M`. -/
theorem fold_index_eq_natAbs_det {M : Matrix n n ℤ} (hM : M.det ≠ 0) :
    Nat.card ((n → ℤ) ⧸ (LinearMap.range (Matrix.toLin' M))) = M.det.natAbs :=
  card_quotient_range_eq_natAbs_det hM

/-- **The size of a mesh.**  A mesh with divisions `n₁, n₂, n₃` has exactly
`n₁ n₂ n₃` points, because those points are the cosets of the sublattice
generated by the diagonal supercell matrix. -/
theorem mesh_card_eq_prod (d : Fin 3 → ℤ) (hd : ∀ i, d i ≠ 0) :
    Nat.card ((Fin 3 → ℤ) ⧸ (LinearMap.range (Matrix.toLin' (Matrix.diagonal d))))
      = (d 0 * d 1 * d 2).natAbs := by
  have hdet : (Matrix.diagonal d).det ≠ 0 := by
    rw [Matrix.det_diagonal]
    simpa [Fin.prod_univ_three] using mul_ne_zero (mul_ne_zero (hd 0) (hd 1)) (hd 2)
  rw [card_quotient_range_eq_natAbs_det hdet, Matrix.det_diagonal, Fin.prod_univ_three]

/-! ### How a symmetry acts on a wavevector -/

/-- **The action on wavevectors.**  A crystal symmetry `x ↦ W x` acts on
fractional reciprocal coordinates by `k ↦ k W⁻¹`: that is precisely the map that
leaves the plane-wave phase `k ⬝ x` unchanged, so the two wavevectors describe
the same physics and may be identified. -/
theorem dotProduct_vecMul_inv_mulVec {R : Type*} [CommRing R] (W : Matrix n n R)
    (hW : IsUnit W.det) (k x : n → R) : (k ᵥ* W⁻¹) ⬝ᵥ (W *ᵥ x) = k ⬝ᵥ x := by
  rw [dotProduct_mulVec, vecMul_vecMul, Matrix.nonsing_inv_mul _ hW, vecMul_one]

/-- A unimodular integer matrix has an integer inverse, which is why the action
on a mesh is exact integer arithmetic. -/
theorem exists_int_inverse {W : Matrix n n ℤ} (hW : W.det = 1 ∨ W.det = -1) :
    ∃ V : Matrix n n ℤ, V * W = 1 ∧ W * V = 1 := by
  have hunit : IsUnit W.det := by
    rcases hW with h | h <;> rw [h]
    · exact isUnit_one
    · exact (isUnit_one).neg
  exact ⟨W⁻¹, Matrix.nonsing_inv_mul _ hunit, Matrix.mul_nonsing_inv _ hunit⟩

/-! ### The mesh as a set of wavevectors -/

/-- The `Γ`-centred mesh with `N` divisions along every axis, as a set of
fractional reciprocal coordinates: the vectors whose `N`-fold multiple is a
lattice vector. -/
def meshSet (N : ℕ) : Set (n → ℝ) := {k | ∀ i, ∃ m : ℤ, (N : ℝ) * k i = m}

omit [Fintype n] [DecidableEq n] in
/-- Every reciprocal-lattice vector is a mesh point. -/
theorem meshSet_int_mem (N : ℕ) (v : n → ℤ) : (fun i => ((v i : ℝ))) ∈ meshSet (n := n) N :=
  fun i => ⟨N * v i, by push_cast; ring⟩

omit [Fintype n] [DecidableEq n] in
/-- **Time reversal.**  A mesh is symmetric about `Γ`, so `k` and `-k` may be
identified and only one of the two has to be listed. -/
theorem meshSet_neg_mem {N : ℕ} {k : n → ℝ} (hk : k ∈ meshSet (n := n) N) :
    -k ∈ meshSet (n := n) N := by
  intro i
  obtain ⟨m, hm⟩ := hk i
  exact ⟨-m, by simpa [mul_neg] using congrArg Neg.neg hm⟩

omit [Fintype n] [DecidableEq n] in
/-- The mesh is closed under addition, so it is a subgroup of the wavevectors. -/
theorem meshSet_add_mem {N : ℕ} {k l : n → ℝ} (hk : k ∈ meshSet (n := n) N)
    (hl : l ∈ meshSet (n := n) N) : k + l ∈ meshSet (n := n) N := by
  intro i
  obtain ⟨m, hm⟩ := hk i
  obtain ⟨p, hp⟩ := hl i
  exact ⟨m + p, by push_cast [Pi.add_apply, mul_add, hm, hp]; ring⟩

omit [DecidableEq n] in
/-- **A mesh carries the symmetry.**  An integer rotation maps the mesh with
equal divisions into itself, so it can be used to fold the mesh into orbits;
this is the condition the code checks before it uses an operation. -/
theorem meshSet_vecMul_mem {N : ℕ} {k : n → ℝ} (hk : k ∈ meshSet (n := n) N)
    (W : Matrix n n ℤ) : k ᵥ* (W.map (Int.cast : ℤ → ℝ)) ∈ meshSet (n := n) N := by
  classical
  intro i
  have hchoice : ∀ j, ∃ m : ℤ, (N : ℝ) * k j = m := hk
  choose m hm using hchoice
  refine ⟨∑ j, m j * W j i, ?_⟩
  push_cast
  rw [vecMul, dotProduct, Finset.mul_sum]
  refine Finset.sum_congr rfl ?_
  intro j _
  rw [← mul_assoc, hm j]
  simp [Matrix.map_apply, mul_comm]

/-- A unimodular rotation *permutes* the mesh: it is a bijection of the mesh
onto itself, so the orbits it generates partition the mesh. -/
theorem meshSet_vecMul_bijective {N : ℕ} {W : Matrix n n ℤ} (hW : W.det = 1 ∨ W.det = -1) :
    Function.Bijective
      (fun k : meshSet (n := n) N =>
        (⟨(k : n → ℝ) ᵥ* (W.map (Int.cast : ℤ → ℝ)), meshSet_vecMul_mem k.2 W⟩ :
          meshSet (n := n) N)) := by
  classical
  obtain ⟨V, hVW, hWV⟩ := exists_int_inverse hW
  have hWV' : (W.map (Int.cast : ℤ → ℝ)) * (V.map (Int.cast : ℤ → ℝ)) = 1 := by
    show W.map ⇑(Int.castRingHom ℝ) * V.map ⇑(Int.castRingHom ℝ) = 1
    rw [← Matrix.map_mul (f := (Int.castRingHom ℝ)) (L := W) (M := V), hWV]
    simp [Matrix.map_one]
  have hVW' : (V.map (Int.cast : ℤ → ℝ)) * (W.map (Int.cast : ℤ → ℝ)) = 1 := by
    show V.map ⇑(Int.castRingHom ℝ) * W.map ⇑(Int.castRingHom ℝ) = 1
    rw [← Matrix.map_mul (f := (Int.castRingHom ℝ)) (L := V) (M := W), hVW]
    simp [Matrix.map_one]
  constructor
  · intro k l hkl
    have := congrArg (fun x : meshSet (n := n) N => (x : n → ℝ) ᵥ* (V.map (Int.cast : ℤ → ℝ))) hkl
    simpa [vecMul_vecMul, hWV', Subtype.ext_iff] using this
  · intro k
    refine ⟨⟨(k : n → ℝ) ᵥ* (V.map (Int.cast : ℤ → ℝ)), meshSet_vecMul_mem k.2 V⟩, ?_⟩
    apply Subtype.ext
    simp [vecMul_vecMul, hVW']

/-! ### Weights are exact orbit sizes -/

/-- **The weights add up.**  For a finite group acting on a finite mesh, the
orbit sizes -- the weights the code writes -- sum to the number of points of the
unreduced mesh, so no point is counted twice and none is dropped. -/
theorem sum_orbit_card_eq_card (G X : Type*) [Group G] [MulAction G X] [Fintype X]
    [DecidableEq X] [Fintype (MulAction.orbitRel.Quotient G X)]
    [∀ ω : MulAction.orbitRel.Quotient G X, Fintype (MulAction.orbit G ω.out)] :
    ∑ ω : MulAction.orbitRel.Quotient G X, Fintype.card (MulAction.orbit G ω.out)
      = Fintype.card X := by
  classical
  rw [← Fintype.card_sigma]
  exact (Fintype.card_congr (MulAction.selfEquivSigmaOrbits G X)).symm

/-! ### The mesh meets the requested spacing -/

/-- **The spacing is met.**  Dividing a reciprocal axis of length `L` into
`⌈L / s⌉` steps makes every step at most `s` long. -/
theorem mesh_spacing_le {L s : ℝ} (hL : 0 < L) (hs : 0 < s) :
    L / (⌈L / s⌉₊ : ℝ) ≤ s := by
  have hpos : (0 : ℝ) < ⌈L / s⌉₊ := by
    have : 0 < L / s := div_pos hL hs
    exact_mod_cast Nat.cast_pos.2 (Nat.ceil_pos.2 this)
  rw [div_le_iff₀ hpos]
  have hceil : L / s ≤ (⌈L / s⌉₊ : ℝ) := Nat.le_ceil _
  have : L ≤ (⌈L / s⌉₊ : ℝ) * s := by
    rw [← div_le_iff₀ hs]
    exact hceil
  linarith [this]

/-- **And no coarser division does.**  One step fewer overshoots the requested
spacing, so the divisions the code chooses are the smallest that work. -/
theorem lt_mesh_spacing_of_pred {L s : ℝ} (hL : 0 < L) (hs : 0 < s)
    (hge : 2 ≤ ⌈L / s⌉₊) : s < L / ((⌈L / s⌉₊ : ℝ) - 1) := by
  have hlt : ((⌈L / s⌉₊ : ℝ) - 1) < L / s := by
    have := Nat.ceil_lt_add_one (le_of_lt (div_pos hL hs))
    linarith
  have hpos : (0 : ℝ) < (⌈L / s⌉₊ : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (⌈L / s⌉₊ : ℝ) := by exact_mod_cast hge
    linarith
  rw [lt_div_iff₀ hpos]
  have := (mul_lt_mul_of_pos_left hlt hs)
  calc s * ((⌈L / s⌉₊ : ℝ) - 1) < s * (L / s) := this
    _ = L := by field_simp

omit [DecidableEq n] in
/-- **The step between neighbouring mesh points.**  Along the reciprocal axis
`b`, consecutive points of an `N`-fold division are `‖b‖ / N` apart. -/
theorem dist_meshPoint_succ (b : EuclideanSpace ℝ n) (N : ℕ) (hN : 0 < N) (j : ℤ) :
    dist ((((j + 1 : ℤ) : ℝ) / N) • b) (((j : ℝ) / N) • b) = ‖b‖ / N := by
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  rw [dist_eq_norm, ← sub_smul, norm_smul]
  have hstep : (((j + 1 : ℤ) : ℝ) / N - (j : ℝ) / N) = 1 / N := by
    push_cast
    field_simp
    ring
  rw [hstep, Real.norm_eq_abs, abs_of_pos (by positivity : (0 : ℝ) < 1 / N)]
  ring

end Cellstine
