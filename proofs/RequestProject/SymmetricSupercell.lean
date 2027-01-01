import Mathlib

/-!
# Rotation-invariant supercells of a square or hexagonal layer

`moire find --symmetric` runs a restricted search: instead of joining two full
families of reduced Gram forms, it enumerates, for each layer, only the
supercells of the special shape `(v, R v)`, where `R` is the quarter turn of a
square layer or the sixth turn of a hexagonal one.  Those are exactly the
sublattices that `R` maps onto themselves, and restricting to them turns the
two-dimensional Gram join into a one-dimensional join on squared lengths.

This module proves the three facts that make that branch honest.

## Main results

* `Cellstine.invariant_eq_span` — a nonzero sublattice that a rotation maps onto
  itself is spanned by `v` and `R v` for one of its own vectors `v`; specialised
  to the two lattice families in `Cellstine.square_invariant_iff_exists_generator`
  and `Cellstine.hex_invariant_iff_exists_generator`.  The enumeration therefore
  misses no rotation-invariant supercell.
* `Cellstine.index_square`, `Cellstine.index_hex` — such a supercell contains
  `Q v` primitive cells, with `Q` the rotation-invariant quadratic form
  `x² + y²` resp. `x² - xy + y²`.  That is the squared length the search sorts
  its tables on, so the reported atom counts and the join key are the same
  number.
* `Cellstine.similarity_of_generators` — a map carrying one rotation-invariant
  cell onto another is a rotation followed by a single overall scale, so the
  deformation the branch reports is isotropic and its size is fixed by the ratio
  of the two cell lengths (`Cellstine.norm_similarity`).
-/

namespace Cellstine

/-! ### Two arithmetic steps -/

/-- The Euclidean step behind the reduction: an integer `a` with
`|2 * (p - a * D)| ≤ D`, that is, `a * D` is a nearest multiple of `D` to `p`. -/
theorem exists_near_multiple (p : ℤ) {D : ℤ} (hD : 0 < D) :
    ∃ a : ℤ, 2 * (p - a * D) ≤ D ∧ -D ≤ 2 * (p - a * D) := by
  refine ⟨(2 * p + D) / (2 * D), ?_, ?_⟩ <;>
  · have hpos : (0 : ℤ) < 2 * D := by omega
    have hsplit : (2 * p + D) % (2 * D) + 2 * D * ((2 * p + D) / (2 * D)) = 2 * p + D :=
      Int.emod_add_mul_ediv _ _
    have hnonneg : 0 ≤ (2 * p + D) % (2 * D) := Int.emod_nonneg _ (by omega)
    have hlt : (2 * p + D) % (2 * D) < 2 * D := Int.emod_lt_of_pos _ hpos
    have hmul : 2 * D * ((2 * p + D) / (2 * D)) = 2 * ((2 * p + D) / (2 * D) * D) := by ring
    omega

/-- The quadratic bound that makes the reduction terminate: if `2X` and `2Y` both
lie in `[-D, D]` and `t² ≤ 1`, then `4 (X² + t X Y + Y²) ≤ 3 D²`.  The two cases
`t = 0` and `t = 1` are the quarter turn and the sixth turn. -/
theorem four_mul_form_le {t X Y D : ℤ} (ht : t ^ 2 ≤ 1)
    (hX : 2 * X ≤ D) (hX' : -D ≤ 2 * X) (hY : 2 * Y ≤ D) (hY' : -D ≤ 2 * Y) :
    4 * (X ^ 2 + t * X * Y + Y ^ 2) ≤ 3 * D ^ 2 := by
  have hupper : t ≤ 1 := by nlinarith [sq_nonneg (t - 1)]
  have hlower : -1 ≤ t := by nlinarith [sq_nonneg (t + 1)]
  have h4X : 4 * X ^ 2 ≤ D ^ 2 := by nlinarith
  have h4Y : 4 * Y ^ 2 ≤ D ^ 2 := by nlinarith
  have hXY : 4 * (X * Y) ≤ D ^ 2 := by nlinarith [sq_nonneg (2 * X - 2 * Y)]
  have hXY' : -(D ^ 2) ≤ 4 * (X * Y) := by nlinarith [sq_nonneg (2 * X + 2 * Y)]
  interval_cases t <;> nlinarith

/-! ### A rotation-invariant sublattice is spanned by `v` and `R v` -/

/-- **Completeness of the symmetric enumeration.**  Let `rot` be a map whose
invariant quadratic form is `Q`, in the sense that
`Q (x • v + y • rot v) = (x² + t x y + y²) * Q v` for a trace `t` with `t² ≤ 1`,
and let every vector be an integer combination of `v` and `rot v` after scaling
by `Q v`.  Then every nonzero `rot`-invariant sublattice of the plane lattice is
spanned by `v` and `rot v` for one of its own vectors `v`. -/
theorem invariant_eq_span {rot : ℤ × ℤ → ℤ × ℤ} {Q : ℤ × ℤ → ℤ} {t : ℤ} (ht : t ^ 2 ≤ 1)
    (hQ_pos : ∀ v : ℤ × ℤ, v ≠ 0 → 0 < Q v)
    (hQ_comb : ∀ (x y : ℤ) (v : ℤ × ℤ), Q (x • v + y • rot v) = (x ^ 2 + t * x * y + y ^ 2) * Q v)
    (hsolve : ∀ v w : ℤ × ℤ, ∃ p q : ℤ, (Q v) • w = p • v + q • rot v)
    (S : Submodule ℤ (ℤ × ℤ)) (hS : ∀ v ∈ S, rot v ∈ S) (hne : S ≠ ⊥) :
    ∃ v ∈ S, v ≠ 0 ∧ S = Submodule.span ℤ {v, rot v} := by
  classical
  -- A shortest nonzero vector of `S`, measured by `Q`.
  have hex : ∃ n : ℕ, ∃ v ∈ S, v ≠ 0 ∧ (Q v).toNat = n := by
    obtain ⟨v, hvS, hv⟩ := (Submodule.ne_bot_iff S).mp hne
    exact ⟨(Q v).toNat, v, hvS, hv, rfl⟩
  obtain ⟨v, hvS, hv, hvn⟩ := Nat.find_spec hex
  have hmin : ∀ w ∈ S, w ≠ 0 → Q v ≤ Q w := by
    intro w hwS hw
    have hnot : ¬ ((Q w).toNat < Nat.find hex) := fun hlt =>
      Nat.find_min hex hlt ⟨w, hwS, hw, rfl⟩
    have hle : Nat.find hex ≤ (Q w).toNat := not_lt.mp hnot
    have hvpos := hQ_pos v hv
    have hwpos := hQ_pos w hw
    omega
  have hD : 0 < Q v := hQ_pos v hv
  have hrotS : rot v ∈ S := hS v hvS
  refine ⟨v, hvS, hv, le_antisymm ?_ ?_⟩
  · -- every element of `S` is an integer combination of `v` and `rot v`
    intro w hwS
    obtain ⟨p, q, hpq⟩ := hsolve v w
    obtain ⟨a, ha, ha'⟩ := exists_near_multiple p hD
    obtain ⟨b, hb, hb'⟩ := exists_near_multiple q hD
    set u : ℤ × ℤ := w - a • v - b • rot v with hu
    have huS : u ∈ S := S.sub_mem (S.sub_mem hwS (S.smul_mem a hvS)) (S.smul_mem b hrotS)
    have hDu : (Q v) • u = (p - a * Q v) • v + (q - b * Q v) • rot v := by
      have : (Q v) • u = (Q v) • w - (Q v * a) • v - (Q v * b) • rot v := by
        simp [hu, smul_sub, mul_smul]
      rw [this, hpq, sub_smul, sub_smul]
      module
    have hQDu : Q ((Q v) • u) = (Q v) ^ 2 * Q u := by
      have h0 : (Q v) • u = (Q v) • u + (0 : ℤ) • rot u := by simp
      rw [h0, hQ_comb]
      ring
    have hQDu' : Q ((Q v) • u)
        = ((p - a * Q v) ^ 2 + t * (p - a * Q v) * (q - b * Q v) + (q - b * Q v) ^ 2) * Q v := by
      rw [hDu, hQ_comb]
    have hbound := four_mul_form_le (t := t) (X := p - a * Q v) (Y := q - b * Q v) (D := Q v)
      ht ha ha' hb hb'
    have hkey : 4 * ((Q v) ^ 2 * Q u) ≤ 3 * (Q v) ^ 2 * Q v := by
      have := hQDu.symm.trans hQDu'
      nlinarith [this, hbound, hD]
    have hu0 : u = 0 := by
      by_contra hune
      have := hmin u huS hune
      nlinarith [hD, this, hkey]
    have hw : w = a • v + b • rot v := by
      have : w - a • v - b • rot v = 0 := hu0
      linear_combination (norm := module) this
    rw [hw]
    exact Submodule.mem_span_pair.mpr ⟨a, b, rfl⟩
  · rw [Submodule.span_le]
    rintro x (rfl | rfl)
    · exact hvS
    · exact hrotS

/-! ### The two lattice families -/

/-- The quarter turn of a square lattice, in lattice coordinates. -/
def rotSquare (v : ℤ × ℤ) : ℤ × ℤ := (-v.2, v.1)

/-- The sixth turn of a hexagonal lattice, in the usual 120-degree basis. -/
def rotHex (v : ℤ × ℤ) : ℤ × ℤ := (v.1 - v.2, v.1)

/-- The quadratic form a quarter turn preserves. -/
def normSquare (v : ℤ × ℤ) : ℤ := v.1 ^ 2 + v.2 ^ 2

/-- The quadratic form a sixth turn preserves. -/
def normHex (v : ℤ × ℤ) : ℤ := v.1 ^ 2 - v.1 * v.2 + v.2 ^ 2

theorem rotSquare_iterate_four (v : ℤ × ℤ) :
    rotSquare (rotSquare (rotSquare (rotSquare v))) = v := by
  simp [rotSquare]

theorem rotHex_iterate_six (v : ℤ × ℤ) :
    rotHex (rotHex (rotHex (rotHex (rotHex (rotHex v))))) = v := by
  simp [rotHex]

theorem normSquare_rotSquare (v : ℤ × ℤ) : normSquare (rotSquare v) = normSquare v := by
  simp only [normSquare, rotSquare]
  ring

theorem normHex_rotHex (v : ℤ × ℤ) : normHex (rotHex v) = normHex v := by
  simp only [normHex, rotHex]
  ring

theorem normSquare_pos {v : ℤ × ℤ} (hv : v ≠ 0) : 0 < normSquare v := by
  have h : v.1 ≠ 0 ∨ v.2 ≠ 0 := by
    by_contra hcon
    push_neg at hcon
    exact hv (Prod.ext hcon.1 hcon.2)
  rcases h with h | h <;> · have := sq_nonneg v.1; have := sq_nonneg v.2
                            simp only [normSquare]
                            positivity

theorem normHex_pos {v : ℤ × ℤ} (hv : v ≠ 0) : 0 < normHex v := by
  have h : v.1 ≠ 0 ∨ v.2 ≠ 0 := by
    by_contra hcon
    push_neg at hcon
    exact hv (Prod.ext hcon.1 hcon.2)
  have h4 : 4 * normHex v = (2 * v.1 - v.2) ^ 2 + 3 * v.2 ^ 2 := by
    simp only [normHex]; ring
  rcases h with h | h
  · rcases eq_or_ne v.2 0 with h2 | h2
    · rw [h2] at h4
      have h1 : 0 < v.1 ^ 2 := by positivity
      nlinarith
    · have : 0 < v.2 ^ 2 := by positivity
      nlinarith [sq_nonneg (2 * v.1 - v.2)]
  · have : 0 < v.2 ^ 2 := by positivity
    nlinarith [sq_nonneg (2 * v.1 - v.2)]

/-- **The index of a rotation-invariant square supercell.**  The cell `(v, R v)`
holds `normSquare v` primitive cells, which is the squared length of `v`; that is
the number the restricted search sorts its table on. -/
theorem index_square (v : ℤ × ℤ) :
    v.1 * (rotSquare v).2 - v.2 * (rotSquare v).1 = normSquare v := by
  simp only [rotSquare, normSquare]
  ring

/-- **The index of a rotation-invariant hexagonal supercell.** -/
theorem index_hex (v : ℤ × ℤ) :
    v.1 * (rotHex v).2 - v.2 * (rotHex v).1 = normHex v := by
  simp only [rotHex, normHex]
  ring

theorem normSquare_comb (x y : ℤ) (v : ℤ × ℤ) :
    normSquare (x • v + y • rotSquare v) = (x ^ 2 + 0 * x * y + y ^ 2) * normSquare v := by
  simp only [normSquare, rotSquare, Prod.smul_mk, Prod.fst_add, Prod.snd_add,
    Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
  ring

theorem normHex_comb (x y : ℤ) (v : ℤ × ℤ) :
    normHex (x • v + y • rotHex v) = (x ^ 2 + 1 * x * y + y ^ 2) * normHex v := by
  simp only [normHex, rotHex, Prod.smul_mk, Prod.fst_add, Prod.snd_add,
    Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
  ring

theorem normSquare_solve (v w : ℤ × ℤ) :
    ∃ p q : ℤ, (normSquare v) • w = p • v + q • rotSquare v := by
  refine ⟨w.1 * v.1 + w.2 * v.2, w.2 * v.1 - w.1 * v.2, ?_⟩
  simp only [normSquare, rotSquare, Prod.ext_iff, Prod.smul_fst, Prod.smul_snd, Prod.fst_add,
    Prod.snd_add, smul_eq_mul]
  constructor <;> ring

theorem normHex_solve (v w : ℤ × ℤ) :
    ∃ p q : ℤ, (normHex v) • w = p • v + q • rotHex v := by
  refine ⟨v.1 * w.1 - (v.1 - v.2) * w.2, -(v.2 * w.1) + v.1 * w.2, ?_⟩
  simp only [normHex, rotHex, Prod.ext_iff, Prod.smul_fst, Prod.smul_snd, Prod.fst_add,
    Prod.snd_add, smul_eq_mul]
  constructor <;> ring

theorem span_rotSquare_invariant (v w : ℤ × ℤ) (hw : w ∈ Submodule.span ℤ {v, rotSquare v}) :
    rotSquare w ∈ Submodule.span ℤ {v, rotSquare v} := by
  obtain ⟨c, d, rfl⟩ := Submodule.mem_span_pair.mp hw
  refine Submodule.mem_span_pair.mpr ⟨-d, c, ?_⟩
  simp only [rotSquare, Prod.ext_iff, Prod.smul_fst, Prod.smul_snd, Prod.fst_add, Prod.snd_add,
    smul_eq_mul, neg_mul]
  constructor <;> ring

theorem span_rotHex_invariant (v w : ℤ × ℤ) (hw : w ∈ Submodule.span ℤ {v, rotHex v}) :
    rotHex w ∈ Submodule.span ℤ {v, rotHex v} := by
  obtain ⟨c, d, rfl⟩ := Submodule.mem_span_pair.mp hw
  refine Submodule.mem_span_pair.mpr ⟨-d, c + d, ?_⟩
  simp only [rotHex, Prod.ext_iff, Prod.smul_fst, Prod.smul_snd, Prod.fst_add, Prod.snd_add,
    smul_eq_mul, neg_mul]
  constructor <;> ring

/-- **The square enumeration is exactly right.**  A nonzero sublattice of a square
lattice is invariant under the quarter turn precisely when it is one of the cells
`(v, R v)` the restricted search enumerates. -/
theorem square_invariant_iff_exists_generator (S : Submodule ℤ (ℤ × ℤ)) (hne : S ≠ ⊥) :
    (∀ v ∈ S, rotSquare v ∈ S) ↔ ∃ v ∈ S, v ≠ 0 ∧ S = Submodule.span ℤ {v, rotSquare v} := by
  constructor
  · intro hS
    exact invariant_eq_span (t := 0) (by norm_num) (fun _ hv => normSquare_pos hv)
      normSquare_comb normSquare_solve S hS hne
  · rintro ⟨v, -, -, rfl⟩
    exact span_rotSquare_invariant v

/-- **The hexagonal enumeration is exactly right.** -/
theorem hex_invariant_iff_exists_generator (S : Submodule ℤ (ℤ × ℤ)) (hne : S ≠ ⊥) :
    (∀ v ∈ S, rotHex v ∈ S) ↔ ∃ v ∈ S, v ≠ 0 ∧ S = Submodule.span ℤ {v, rotHex v} := by
  constructor
  · intro hS
    exact invariant_eq_span (t := 1) (by norm_num) (fun _ hv => normHex_pos hv)
      normHex_comb normHex_solve S hS hne
  · rintro ⟨v, -, -, rfl⟩
    exact span_rotHex_invariant v

/-! ### The join of two symmetric cells is isotropic -/

/-- **A symmetric cell is carried onto a symmetric cell by a similarity.**  Read
the layer plane as `ℂ` and the rotation as multiplication by `ζ`.  A real-linear
map that sends the cell `(v, ζ v)` of one layer onto the cell `(w, ζ w)` of the
other agrees with multiplication by `w / v` on the whole cell, so it is a rotation
composed with a single overall scale: no shear and no anisotropy.  That is why the
restricted branch may join its two tables on squared lengths alone. -/
theorem similarity_of_generators {v w ζ : ℂ} (hv : v ≠ 0) (T : ℂ →ₗ[ℝ] ℂ)
    (h1 : T v = w) (h2 : T (ζ * v) = ζ * w) (a b : ℝ) :
    T (a • v + b • (ζ * v)) = (w / v) * (a • v + b • (ζ * v)) := by
  have hdiv : w / v * v = w := div_mul_cancel₀ w hv
  rw [map_add, map_smul, map_smul, h1, h2]
  simp only [Complex.real_smul, mul_add]
  rw [show (a : ℂ) * w = (a : ℂ) * (w / v * v) by rw [hdiv],
    show (b : ℂ) * (ζ * w) = (b : ℂ) * (ζ * (w / v * v)) by rw [hdiv]]
  ring

/-- The similarity scales every length by the ratio of the two cell lengths, so
both principal stretches are `‖w‖ / ‖v‖` and the logarithmic strain the branch
reports is isotropic. -/
theorem norm_similarity (v w z : ℂ) : ‖(w / v) * z‖ = (‖w‖ / ‖v‖) * ‖z‖ := by
  rw [norm_mul, norm_div]

end Cellstine
