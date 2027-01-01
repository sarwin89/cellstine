import Mathlib

/-!
# The lattice points of a Miller plane, exactly

`interface/surface/surface_cell.py` used to find the in-plane lattice vectors of
a `(hkl)` plane by enumerating a box of integer coefficients and keeping the
combinations that happen to be perpendicular to the plane normal.  A box is a
guess: on a skew cell the short in-plane vectors sit at coefficients far outside
any fixed range, and the routine then returned a needlessly long, needlessly
sharp cell of the plane lattice — a `1 x 14.3` cell at `1.2°` where the plane
lattice really has a `0.74 x 0.43` cell at `103°`.

The routine now builds the plane lattice itself.  Writing the plane as an
integer linear form `f` on the coefficients of the primitive basis, the lattice
points of the plane are exactly the integer vectors it annihilates, and one
extended Euclid step writes down a basis of them:

* `g = gcd (f 0) (f 1) = p * f 0 + q * f 1`, `f 0 = g * a₀`, `f 1 = g * a₁`;
* `d = gcd g (f 2)`, `g = d * b`, `f 2 = d * c`, and `s * b + t * c = 1`;
* `u = (a₁, -a₀, 0)` and `v = (-p c, -q c, b)`.

This file proves that `u` and `v` really are a basis of the plane lattice:

* `Cellstine.Plane.formValue_kernelFst`, `Cellstine.Plane.formValue_kernelSnd` —
  both lie in the plane;
* `Cellstine.Plane.exists_kernel_coords` — and every lattice point of the plane
  is an integer combination of them, so nothing is missed;
* `Cellstine.Plane.mem_span_iff_formValue_eq_zero` — the two statements
  together: the span of the pair *is* the plane lattice;
* `Cellstine.Plane.kernel_minors` — the `2 x 2` minors of the pair are the
  reduced form `f / d` itself, so the pair is independent whenever `f ≠ 0`;
* `Cellstine.Plane.exists_formSplit` — the Euclid step always delivers the data
  above, for any form whose first two entries are not both zero;
* `Cellstine.Plane.exists_kernel_coords_axis` — and the remaining case, a form
  `(0, 0, f₂)`, has the first two axes as its plane lattice.

`cellstine.core.reduction.plane_form_kernel_basis` is this construction, and
`RequestProject/SurfacePlaneBasis.lean` takes over from here: a Lagrange–Gauss
reduction of *a basis* of the plane lattice realises its two successive minima,
and the pair the surface builder then selects is primitive with a cell angle in
`(60, 120]` degrees.

## Main results

* `Cellstine.Plane.exists_kernel_coords`
* `Cellstine.Plane.mem_span_iff_formValue_eq_zero`
* `Cellstine.Plane.kernel_minors`
* `Cellstine.Plane.exists_formSplit`
-/

namespace Cellstine.Plane

/-- The value of the integer linear form `f` on the coefficient vector `m`: the
component of the lattice vector `m` along the plane normal, in units in which it
is an integer. -/
def formValue (f m : Fin 3 → ℤ) : ℤ := m 0 * f 0 + m 1 * f 1 + m 2 * f 2

/-- The first basis vector of the plane lattice: `(a₁, -a₀, 0)`, where
`f 0 = g * a₀` and `f 1 = g * a₁`. -/
def kernelFst (a₀ a₁ : ℤ) : Fin 3 → ℤ := ![a₁, -a₀, 0]

/-- The second basis vector of the plane lattice: `(-p c, -q c, b)`, where
`p * f 0 + q * f 1 = g`, `g = d * b` and `f 2 = d * c`. -/
def kernelSnd (p q b c : ℤ) : Fin 3 → ℤ := ![-(p * c), -(q * c), b]

@[simp] theorem formValue_linear (f u v : Fin 3 → ℤ) (x y : ℤ) :
    formValue f (fun i => x * u i + y * v i) = x * formValue f u + y * formValue f v := by
  simp [formValue]
  ring

/-- The first vector lies in the plane. -/
theorem formValue_kernelFst {f : Fin 3 → ℤ} {g a₀ a₁ : ℤ}
    (h₀ : f 0 = g * a₀) (h₁ : f 1 = g * a₁) :
    formValue f (kernelFst a₀ a₁) = 0 := by
  simp only [formValue, kernelFst, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
    Matrix.cons_val_two, Matrix.tail_cons, h₀, h₁]
  ring

/-- The second vector lies in the plane. -/
theorem formValue_kernelSnd {f : Fin 3 → ℤ} {g d p q b c : ℤ}
    (hg : p * f 0 + q * f 1 = g) (hb : g = d * b) (hc : f 2 = d * c) :
    formValue f (kernelSnd p q b c) = 0 := by
  have : b * f 2 = g * c := by rw [hc, hb]; ring
  simp only [formValue, kernelSnd, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
    Matrix.cons_val_two, Matrix.tail_cons]
  linear_combination -c * hg + this

/-- The two quotients `a₀ = f 0 / g` and `a₁ = f 1 / g` are coprime, with the
same Bézout coefficients as `f 0` and `f 1`. -/
theorem bezout_quotients {f : Fin 3 → ℤ} {g p q a₀ a₁ : ℤ}
    (h₀ : f 0 = g * a₀) (h₁ : f 1 = g * a₁) (hg : p * f 0 + q * f 1 = g) (hgne : g ≠ 0) :
    p * a₀ + q * a₁ = 1 := by
  have expand : p * (g * a₀) + q * (g * a₁) = g := by rw [← h₀, ← h₁]; exact hg
  have key : g * (p * a₀ + q * a₁) = g * 1 := by linear_combination expand
  exact mul_left_cancel₀ hgne key

/-- **Nothing is missed.**  Every integer vector the form annihilates — every
lattice point of the plane — is an integer combination of the two basis vectors
the Euclid step writes down. -/
theorem exists_kernel_coords {f m : Fin 3 → ℤ} {g d p q a₀ a₁ b c s t : ℤ}
    (h₀ : f 0 = g * a₀) (h₁ : f 1 = g * a₁) (hg : p * f 0 + q * f 1 = g)
    (hb : g = d * b) (hc : f 2 = d * c) (hst : s * b + t * c = 1)
    (hgne : g ≠ 0) (hdne : d ≠ 0) (hm : formValue f m = 0) :
    ∃ x y : ℤ, ∀ i, m i = x * kernelFst a₀ a₁ i + y * kernelSnd p q b c i := by
  have hpq : p * a₀ + q * a₁ = 1 := bezout_quotients h₀ h₁ hg hgne
  have hbne : b ≠ 0 := by
    rintro rfl
    exact hgne (by simpa using hb)
  obtain ⟨k, hk⟩ : ∃ k : ℤ, k = m 0 * a₀ + m 1 * a₁ := ⟨_, rfl⟩
  have hm' : (m 0 * a₀ + m 1 * a₁) * g + m 2 * (d * c) = 0 := by
    have h := hm
    simp only [formValue, h₀, h₁, hc] at h
    linear_combination h
  -- the form says `g k = - m₂ f₂`, and after cancelling `d` this is `b k = - m₂ c`
  have hgk : d * (b * k) = d * (-(m 2 * c)) := by
    rw [hk]
    linear_combination hm' - (m 0 * a₀ + m 1 * a₁) * hb
  have hbk : b * k = -(m 2 * c) := mul_left_cancel₀ hdne hgk
  obtain ⟨y, hy⟩ : ∃ y : ℤ, y = s * m 2 - t * k := ⟨_, rfl⟩
  have hym : b * y = m 2 := by
    rw [hy]
    linear_combination m 2 * hst - t * hbk
  obtain ⟨w₀, hw₀⟩ : ∃ w : ℤ, w = m 0 + y * (p * c) := ⟨_, rfl⟩
  obtain ⟨w₁, hw₁⟩ : ∃ w : ℤ, w = m 1 + y * (q * c) := ⟨_, rfl⟩
  -- the part of `m` left after removing `y • v` lies along `u`
  have hw : w₀ * a₀ + w₁ * a₁ = 0 := by
    have hbw : b * (w₀ * a₀ + w₁ * a₁) = 0 := by
      have expand : b * (w₀ * a₀ + w₁ * a₁) = b * k + (b * y) * (c * (p * a₀ + q * a₁)) := by
        rw [hw₀, hw₁, hk]; ring
      rw [expand, hbk, hym, hpq]
      ring
    exact (mul_eq_zero.1 hbw).resolve_left hbne
  obtain ⟨x, hx⟩ : ∃ x : ℤ, x = q * w₀ - p * w₁ := ⟨_, rfl⟩
  have hxa₁ : x * a₁ = w₀ := by
    have hone : w₀ * (p * a₀ + q * a₁) = w₀ := by rw [hpq]; ring
    rw [hx]
    linear_combination hone - p * hw
  have hxa₀ : x * (-a₀) = w₁ := by
    have hone : w₁ * (p * a₀ + q * a₁) = w₁ := by rw [hpq]; ring
    rw [hx]
    linear_combination hone - q * hw
  refine ⟨x, y, ?_⟩
  intro i
  fin_cases i
  · show m 0 = x * kernelFst a₀ a₁ 0 + y * kernelSnd p q b c 0
    simp only [kernelFst, kernelSnd, Matrix.cons_val_zero]
    linear_combination -hxa₁ - hw₀
  · show m 1 = x * kernelFst a₀ a₁ 1 + y * kernelSnd p q b c 1
    simp only [kernelFst, kernelSnd, Matrix.cons_val_one, Matrix.cons_val_zero]
    linear_combination -hxa₀ - hw₁
  · show m 2 = x * kernelFst a₀ a₁ 2 + y * kernelSnd p q b c 2
    simp only [kernelFst, kernelSnd, Matrix.cons_val_two, Matrix.tail_cons, Matrix.head_cons]
    linear_combination -hym

/-- **The pair spans exactly the plane lattice.**  An integer vector is an
integer combination of the two basis vectors precisely when the form annihilates
it. -/
theorem mem_span_iff_formValue_eq_zero {f m : Fin 3 → ℤ} {g d p q a₀ a₁ b c s t : ℤ}
    (h₀ : f 0 = g * a₀) (h₁ : f 1 = g * a₁) (hg : p * f 0 + q * f 1 = g)
    (hb : g = d * b) (hc : f 2 = d * c) (hst : s * b + t * c = 1)
    (hgne : g ≠ 0) (hdne : d ≠ 0) :
    m ∈ Submodule.span ℤ ({kernelFst a₀ a₁, kernelSnd p q b c} : Set (Fin 3 → ℤ)) ↔
      formValue f m = 0 := by
  constructor
  · intro hmem
    obtain ⟨x, y, rfl⟩ := Submodule.mem_span_pair.1 hmem
    have : (x • kernelFst a₀ a₁ + y • kernelSnd p q b c) =
        fun i => x * kernelFst a₀ a₁ i + y * kernelSnd p q b c i := by
      funext i; simp
    rw [this, formValue_linear, formValue_kernelFst h₀ h₁, formValue_kernelSnd hg hb hc]
    ring
  · intro hm
    obtain ⟨x, y, hxy⟩ := exists_kernel_coords h₀ h₁ hg hb hc hst hgne hdne hm
    refine Submodule.mem_span_pair.2 ⟨x, y, ?_⟩
    funext i
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    exact (hxy i).symm

/-- **The pair is independent, and its index in the plane lattice is one.**  The
three `2 x 2` minors of the pair are the entries of the reduced form `f / d`, up
to sign; in particular they cannot all vanish unless `f` does. -/
theorem kernel_minors {f : Fin 3 → ℤ} {g d p q a₀ a₁ b c : ℤ}
    (h₀ : f 0 = g * a₀) (h₁ : f 1 = g * a₁) (hb : g = d * b) (hc : f 2 = d * c)
    (hpq : p * a₀ + q * a₁ = 1) :
    (kernelFst a₀ a₁ 0 * kernelSnd p q b c 1 - kernelFst a₀ a₁ 1 * kernelSnd p q b c 0) * d
        = -f 2 ∧
      (kernelFst a₀ a₁ 0 * kernelSnd p q b c 2 - kernelFst a₀ a₁ 2 * kernelSnd p q b c 0) * d
        = f 1 ∧
      (kernelFst a₀ a₁ 1 * kernelSnd p q b c 2 - kernelFst a₀ a₁ 2 * kernelSnd p q b c 1) * d
        = -f 0 := by
  simp only [kernelFst, kernelSnd, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.head_cons,
    Matrix.cons_val_two, Matrix.tail_cons]
  refine ⟨?_, ?_, ?_⟩
  · rw [hc]; linear_combination (-(d * c)) * hpq
  · rw [h₁, hb]; ring
  · rw [h₀, hb]; ring

/-- The Euclid step always has the data the construction needs, for any form
whose first two entries are not both zero. -/
theorem exists_formSplit (f : Fin 3 → ℤ) (h : f 0 ≠ 0 ∨ f 1 ≠ 0) :
    ∃ g d p q a₀ a₁ b c s t : ℤ,
      f 0 = g * a₀ ∧ f 1 = g * a₁ ∧ p * f 0 + q * f 1 = g ∧ g = d * b ∧ f 2 = d * c ∧
        s * b + t * c = 1 ∧ g ≠ 0 ∧ d ≠ 0 := by
  set g : ℤ := (Int.gcd (f 0) (f 1) : ℤ) with hgdef
  have hgne : g ≠ 0 := by
    simp only [hgdef, ne_eq, Int.natCast_eq_zero, Int.gcd_eq_zero_iff, not_and_or]
    exact h
  obtain ⟨a₀, ha₀⟩ : g ∣ f 0 := Int.gcd_dvd_left (f 0) (f 1)
  obtain ⟨a₁, ha₁⟩ : g ∣ f 1 := Int.gcd_dvd_right (f 0) (f 1)
  set d : ℤ := (Int.gcd g (f 2) : ℤ) with hddef
  have hdne : d ≠ 0 := by
    simp only [hddef, ne_eq, Int.natCast_eq_zero, Int.gcd_eq_zero_iff, not_and_or]
    exact Or.inl hgne
  obtain ⟨b, hb⟩ : d ∣ g := Int.gcd_dvd_left g (f 2)
  obtain ⟨c, hc⟩ : d ∣ f 2 := Int.gcd_dvd_right g (f 2)
  refine ⟨g, d, Int.gcdA (f 0) (f 1), Int.gcdB (f 0) (f 1), a₀, a₁, b, c,
    Int.gcdA g (f 2), Int.gcdB g (f 2), ha₀, ha₁, ?_, hb, hc, ?_, hgne, hdne⟩
  · have := Int.gcd_eq_gcd_ab (f 0) (f 1)
    rw [hgdef]
    linarith [this]
  · have hd : (d : ℤ) = g * Int.gcdA g (f 2) + f 2 * Int.gcdB g (f 2) := by
      simpa [hddef] using Int.gcd_eq_gcd_ab g (f 2)
    have : d * (Int.gcdA g (f 2) * b + Int.gcdB g (f 2) * c) = d * 1 := by
      rw [mul_one]
      calc d * (Int.gcdA g (f 2) * b + Int.gcdB g (f 2) * c)
          = (d * b) * Int.gcdA g (f 2) + (d * c) * Int.gcdB g (f 2) := by ring
        _ = g * Int.gcdA g (f 2) + f 2 * Int.gcdB g (f 2) := by rw [← hb, ← hc]
        _ = d := hd.symm
    have := mul_left_cancel₀ hdne this
    linarith [this]

/-- The remaining case: a form `(0, 0, f₂)` with `f₂ ≠ 0` has the first two axes
as its plane lattice. -/
theorem exists_kernel_coords_axis {f m : Fin 3 → ℤ}
    (h₀ : f 0 = 0) (h₁ : f 1 = 0) (h₂ : f 2 ≠ 0) (hm : formValue f m = 0) :
    ∃ x y : ℤ, ∀ i, m i = x * (![1, 0, 0] : Fin 3 → ℤ) i + y * (![0, 1, 0] : Fin 3 → ℤ) i := by
  have hm2 : m 2 = 0 := by
    have : m 2 * f 2 = 0 := by
      simpa [formValue, h₀, h₁] using hm
    exact (mul_eq_zero.1 this).resolve_right h₂
  refine ⟨m 0, m 1, ?_⟩
  intro i
  fin_cases i <;> simp [hm2]

end Cellstine.Plane
