import Mathlib

/-!
# When a stack of atomic layers closes up on itself

`interface surface BULK.vasp --miller HKL --layers N --vacuum 0` is asked for the
*bulk* cell of a face rather than a slab: the cell has to tile space, so the
stack of `N` layers must join its own image across the boundary.  Layers of a
face are laterally offset from one another -- an `fcc` `(111)` stack runs
`ABCABC` -- and the cell axis `c` is perpendicular to the plane, so the stack
closes up exactly when `N` is a whole number of stacking periods.  That is the
rule `interface/surface/surface_cell.py` enforces, and the statements below are
what it rests on.

## Main results

* `Cellstine.isStackPeriod_iff_dvd` — for a stack whose least period is `p`,
  translating it by `L` layers is a symmetry **iff** `p ∣ L`.  This is why a
  vacuum-free cell is refused unless the layer count is a multiple of `p`: no
  other count closes the stack, however large it is.
* `Cellstine.fcc111_isStackPeriod_iff`, `Cellstine.fcc111_not_isStackPeriod_four`
  — the `ABCABC` stack of a close-packed face has least period three, so four
  layers of it are a stacking fault and not the crystal.
* `Cellstine.stack_height`, `Cellstine.stack_count` — over `m` periods the cell
  grows by `m` repeat heights and gains `m` periods' worth of atoms.
* `Cellstine.stack_density` — hence the cell holds the bulk atomic density,
  whatever multiple of the period was asked for.
* `Cellstine.density_span_lt_density_repeat` — measuring the cell from the first
  layer to the *last* one, instead of to its repeat, reports a density strictly
  above the bulk value.  That is the error a vacuum-free cell of height
  `(N - 1) d` makes, and the reason the height is taken to the repeat.
-/

namespace Cellstine

/-- `layer k` is what sits on the `k`-th atomic plane of a stack: its species and
its in-plane positions, read modulo the surface lattice.  `IsStackPeriod layer n`
says that sliding the stack by `n` planes leaves every plane as it found it, so
a cell of `n` planes joins its own image. -/
def IsStackPeriod {α : Type*} (layer : ℤ → α) (n : ℤ) : Prop :=
  Function.Periodic layer n

theorem isStackPeriod_iff {α : Type*} {layer : ℤ → α} {n : ℤ} :
    IsStackPeriod layer n ↔ ∀ k, layer (k + n) = layer k := Iff.rfl

theorem IsStackPeriod.zero {α : Type*} (layer : ℤ → α) : IsStackPeriod layer 0 := by
  intro k; simp

theorem IsStackPeriod.add {α : Type*} {layer : ℤ → α} {m n : ℤ}
    (hm : IsStackPeriod layer m) (hn : IsStackPeriod layer n) :
    IsStackPeriod layer (m + n) :=
  Function.Periodic.add_period hm hn

theorem IsStackPeriod.sub {α : Type*} {layer : ℤ → α} {m n : ℤ}
    (hm : IsStackPeriod layer m) (hn : IsStackPeriod layer n) :
    IsStackPeriod layer (m - n) :=
  Function.Periodic.sub_period hm hn

/-- A whole number of periods is a period: a cell of `m` stacking periods closes
up just as one period does. -/
theorem IsStackPeriod.mul_left {α : Type*} {layer : ℤ → α} {p : ℤ}
    (hp : IsStackPeriod layer p) (m : ℤ) : IsStackPeriod layer (m * p) := by
  have := Function.Periodic.int_mul hp m
  simpa using this

/-- **The rule the builder enforces.**  If the stack repeats after `p` planes and
after no fewer, then translating it by `L` planes is a symmetry exactly when `p`
divides `L`.  A vacuum-free cell of `L` layers is therefore the crystal when
`p ∣ L`, and a stacking fault otherwise. -/
theorem isStackPeriod_iff_dvd {α : Type*} {layer : ℤ → α} {p : ℤ} (hp : 0 < p)
    (hper : IsStackPeriod layer p)
    (hleast : ∀ q : ℤ, 0 < q → q < p → ¬ IsStackPeriod layer q) (L : ℤ) :
    IsStackPeriod layer L ↔ p ∣ L := by
  constructor
  · intro hL
    have hmul : IsStackPeriod layer (p * (L / p)) := by
      simpa [mul_comm] using hper.mul_left (L / p)
    have hmod : IsStackPeriod layer (L % p) := by
      rw [Int.emod_def]
      exact hL.sub hmul
    rcases (Int.emod_nonneg L hp.ne').lt_or_eq with hpos | hzero
    · exact absurd hmod (hleast _ hpos (Int.emod_lt_of_pos L hp))
    · exact Int.dvd_of_emod_eq_zero hzero.symm
  · rintro ⟨m, rfl⟩
    simpa [mul_comm] using hper.mul_left m

/-! ## The `ABCABC` stack of a close-packed face -/

/-- The `(111)` stack of a face-centred crystal: plane `k` is offset by `k`
lateral steps, and three steps return to where the stack began. -/
def fcc111Layer (k : ℤ) : ZMod 3 := (k : ZMod 3)

theorem fcc111_isStackPeriod_three : IsStackPeriod fcc111Layer 3 := by
  intro k
  simp only [fcc111Layer, Int.cast_add]
  norm_num
  decide

theorem fcc111_not_isStackPeriod_of_lt {q : ℤ} (hq : 0 < q) (hlt : q < 3) :
    ¬ IsStackPeriod fcc111Layer q := by
  intro h
  have h0 := h 0
  simp only [fcc111Layer, zero_add] at h0
  interval_cases q <;> exact absurd h0 (by decide)

/-- A close-packed `ABCABC` stack closes up after `L` layers exactly when three
divides `L`. -/
theorem fcc111_isStackPeriod_iff (L : ℤ) : IsStackPeriod fcc111Layer L ↔ (3 : ℤ) ∣ L :=
  isStackPeriod_iff_dvd (by norm_num) fcc111_isStackPeriod_three
    (fun q hq hlt => fcc111_not_isStackPeriod_of_lt hq hlt) L

/-- Four layers of an `ABCABC` stack are `ABCA`: a stacking fault, not the
crystal. -/
theorem fcc111_not_isStackPeriod_four : ¬ IsStackPeriod fcc111Layer 4 := by
  rw [fcc111_isStackPeriod_iff]
  decide

/-! ## The cell of `m` periods holds the bulk density -/

/-- Over one stacking period the planes climb by the repeat height `H`, so over
`m` of them the cell is `m * H` tall. -/
theorem stack_height {z : ℤ → ℝ} {p : ℤ} {H : ℝ} (hz : ∀ k, z (k + p) = z k + H) (m : ℕ) :
    z (m * p) = z 0 + m * H := by
  induction m with
  | zero => simp
  | succ m ih =>
    have hstep : ((m : ℤ) + 1) * p = (m : ℤ) * p + p := by ring
    have : z (((m : ℕ) + 1 : ℕ) * p) = z ((m : ℤ) * p) + H := by
      push_cast [hstep]
      exact hz _
    rw [this, ih]
    push_cast
    ring

/-- Each period carries the same atoms, so `m` periods carry `m` times as many. -/
theorem stack_count {n : ℤ → ℕ} {p : ℕ} (hn : IsStackPeriod n (p : ℤ)) (m : ℕ) :
    ∑ i ∈ Finset.range (m * p), n (i : ℤ) = m * ∑ i ∈ Finset.range p, n (i : ℤ) := by
  induction m with
  | zero => simp
  | succ m ih =>
    have hsplit : (m + 1) * p = m * p + p := by ring
    rw [hsplit, Finset.sum_range_add, ih]
    have hshift : ∀ i : ℕ, n ((m * p + i : ℕ) : ℤ) = n (i : ℤ) := by
      intro i
      have h := (hn.mul_left (m : ℤ)) (i : ℤ)
      push_cast
      rw [add_comm ((m : ℤ) * (p : ℤ)) (i : ℤ)]
      exact h
    simp only [hshift]
    ring

/-- **The bulk density.**  A vacuum-free cell of `m` stacking periods holds `m`
periods' worth of atoms in `m` repeat heights, so its atomic density is the bulk
one -- the same for every `m`, and independent of how thick a cell was asked
for. -/
theorem stack_density {z : ℤ → ℝ} {n : ℤ → ℕ} {p m : ℕ} {H : ℝ} (hm : 0 < m)
    (hz : ∀ k, z (k + (p : ℤ)) = z k + H) (hn : IsStackPeriod n (p : ℤ)) :
    (∑ i ∈ Finset.range (m * p), (n (i : ℤ) : ℝ)) / (z ((m * p : ℕ) : ℤ) - z 0)
      = (∑ i ∈ Finset.range p, (n (i : ℤ) : ℝ)) / H := by
  have hmne : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
  have hheight : z ((m * p : ℕ) : ℤ) - z 0 = (m : ℝ) * H := by
    have := stack_height (z := z) (p := (p : ℤ)) hz m
    push_cast at this ⊢
    rw [this]
    ring
  have hcount : (∑ i ∈ Finset.range (m * p), (n (i : ℤ) : ℝ))
      = (m : ℝ) * ∑ i ∈ Finset.range p, (n (i : ℤ) : ℝ) := by
    have hcast := congrArg (fun t : ℕ => (t : ℝ)) (stack_count (n := n) (p := p) hn m)
    push_cast at hcast
    exact hcast
  rw [hheight, hcount, mul_div_mul_left _ _ hmne]

/-- Measuring a vacuum-free cell from its first plane to its *last* one, instead
of to the repeat of the first, leaves out the closing spacing and so reports a
density strictly above the bulk value. -/
theorem density_span_lt_density_repeat {span repeat_ count : ℝ} (hspan : 0 < span)
    (hlt : span < repeat_) (hcount : 0 < count) :
    count / repeat_ < count / span :=
  div_lt_div_of_pos_left hcount hspan hlt

end Cellstine
