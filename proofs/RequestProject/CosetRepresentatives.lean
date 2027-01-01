import Mathlib

/-!
# Filling a supercell exactly: the Hermite box of coset representatives

`moire/builder/generator.py` builds a moire supercell by copying each atom of a
primitive layer once per lattice translation that the supercell contains.  The
naive way to do that is to scan a generous box of translations and throw away
the images that land on top of one another, which needs a distance tolerance
and silently loses or duplicates atoms when the tolerance is wrong.  The
implementation instead *enumerates the cosets exactly*: it puts the transpose of
the integer supercell matrix `M` into column Hermite normal form
`[[h₁₁, h₁₂], [0, h₂₂]]` and takes the box `0 ≤ x < h₁₁`, `0 ≤ y < h₂₂`.

This file proves that this is right, in two steps.

* `Cellstine.latticeOf_eq_hnf` — the two columns the implementation computes
  from `gcd` and a Bezout pair really do span the same lattice as the columns
  they came from.  This is the correctness of `_column_hermite_normal_form`.
* `Cellstine.existsUnique_mem_hnfBox` — the box is a *transversal*: every
  translation of `ℤ²` is congruent to exactly one point of the box modulo that
  lattice.  So the enumeration produces no duplicate image and misses none.
* `Cellstine.card_hnfBox`, `Cellstine.hnf_card_eq_abs_det` — the box holds
  `h₁₁ · h₂₂ = |det M|` points, which is the number of primitive cells the
  supercell contains, so every atom is copied exactly `|det M|` times.

The counting statement is what makes the built structure's composition exact:
no tolerance is involved anywhere, and the atom count of the output is decided
by the integers alone.
-/

namespace Cellstine

/-- The lattice spanned by two integer plane vectors -- for the supercell
enumeration, the columns of the transposed supercell matrix. -/
def latticeOf (u v : ℤ × ℤ) : Submodule ℤ (ℤ × ℤ) := Submodule.span ℤ {u, v}

theorem mem_latticeOf {u v w : ℤ × ℤ} :
    w ∈ latticeOf u v ↔ ∃ a b : ℤ, a • u + b • v = w :=
  Submodule.mem_span_pair

theorem left_mem_latticeOf (u v : ℤ × ℤ) : u ∈ latticeOf u v :=
  mem_latticeOf.2 ⟨1, 0, by simp⟩

theorem right_mem_latticeOf (u v : ℤ × ℤ) : v ∈ latticeOf u v :=
  mem_latticeOf.2 ⟨0, 1, by simp⟩

/-- Reducing one generator by a multiple of the other does not change the
lattice: this is the `mod h₁₁` step the implementation applies to `h₁₂`. -/
theorem latticeOf_reduce (u v : ℤ × ℤ) (k : ℤ) : latticeOf u (v - k • u) = latticeOf u v := by
  apply le_antisymm
  · rw [latticeOf, Submodule.span_le]
    rintro w (rfl | rfl)
    · exact left_mem_latticeOf _ _
    · exact Submodule.sub_mem _ (right_mem_latticeOf u v)
        (Submodule.smul_mem _ _ (left_mem_latticeOf u v))
  · rw [latticeOf, Submodule.span_le]
    rintro w (rfl | rfl)
    · exact left_mem_latticeOf _ _
    · have h1 : w ∈ latticeOf u (w - k • u) := by
        refine mem_latticeOf.2 ⟨k, 1, ?_⟩
        simp
      exact h1

/-! ## The column Hermite normal form of a `2 × 2` integer matrix -/

section Hnf

variable {m00 m01 m10 m11 : ℤ}

/-- The columns the implementation computes -- `(|det| / g, 0)` and the Bezout
combination, `g = gcd(m₁₀, m₁₁)` -- span the same lattice as the original
columns `(m₀₀, m₁₀)` and `(m₀₁, m₁₁)`. -/
theorem latticeOf_eq_hnf {g x y : ℤ} (hg : g = (Int.gcd m10 m11 : ℤ)) (hgpos : 0 < g)
    (hbez : x * m10 + y * m11 = g) {d : ℤ} (hd : d = m00 * m11 - m01 * m10) :
    latticeOf (d / g, 0) (x * m00 + y * m01, g) = latticeOf (m00, m10) (m01, m11) := by
  have hgd10 : g ∣ m10 := by rw [hg]; exact Int.gcd_dvd_left m10 m11
  have hgd11 : g ∣ m11 := by rw [hg]; exact Int.gcd_dvd_right m10 m11
  obtain ⟨p, hp⟩ := hgd10
  obtain ⟨q, hq⟩ := hgd11
  have hgne : g ≠ 0 := ne_of_gt hgpos
  -- the Bezout identity in reduced form
  have hxpyq : x * p + y * q = 1 := by
    have : g * (x * p + y * q) = g * 1 := by
      rw [mul_one]
      calc g * (x * p + y * q) = x * (g * p) + y * (g * q) := by ring
        _ = x * m10 + y * m11 := by rw [← hp, ← hq]
        _ = g := hbez
    exact mul_left_cancel₀ hgne this
  have hdg : d / g = q * m00 - p * m01 := by
    have : d = g * (q * m00 - p * m01) := by
      rw [hd, hp, hq]; ring
    rw [this, Int.mul_ediv_cancel_left _ hgne]
  apply le_antisymm
  · rw [latticeOf, Submodule.span_le]
    rintro w (rfl | rfl)
    · refine mem_latticeOf.2 ⟨q, -p, ?_⟩
      have h1 : q * m00 + -p * m01 = d / g := by rw [hdg]; ring
      have h2 : q * m10 + -p * m11 = 0 := by rw [hp, hq]; ring
      ext
      · simpa using h1
      · simpa using h2
    · refine mem_latticeOf.2 ⟨x, y, ?_⟩
      have h2 : x * m10 + y * m11 = g := hbez
      ext
      · simp
      · simpa using h2
  · rw [latticeOf, Submodule.span_le]
    rintro w (rfl | rfl)
    · -- (m₀₀, m₁₀) = y • (d / g, 0) + p • (Bezout, g)
      refine mem_latticeOf.2 ⟨y, p, ?_⟩
      have h1 : y * (d / g) + p * (x * m00 + y * m01) = m00 := by
        rw [hdg]
        have : y * (q * m00 - p * m01) + p * (x * m00 + y * m01) = m00 * (x * p + y * q) := by
          ring
        rw [this, hxpyq, mul_one]
      have h2 : y * 0 + p * g = m10 := by rw [hp]; ring
      ext
      · simpa using h1
      · simpa using h2
    · -- (m₀₁, m₁₁) = -x • (d / g, 0) + q • (Bezout, g)
      refine mem_latticeOf.2 ⟨-x, q, ?_⟩
      have h1 : -x * (d / g) + q * (x * m00 + y * m01) = m01 := by
        rw [hdg]
        have : -x * (q * m00 - p * m01) + q * (x * m00 + y * m01) = m01 * (x * p + y * q) := by
          ring
        rw [this, hxpyq, mul_one]
      have h2 : -x * 0 + q * g = m11 := by rw [hq]; ring
      ext
      · simpa using h1
      · simpa using h2

theorem latticeOf_neg_left (u v : ℤ × ℤ) : latticeOf (-u) v = latticeOf u v := by
  ext w
  constructor
  · intro hw
    obtain ⟨a, b, hab⟩ := mem_latticeOf.1 hw
    exact mem_latticeOf.2 ⟨-a, b, by rw [← hab]; ext <;> simp⟩
  · intro hw
    obtain ⟨a, b, hab⟩ := mem_latticeOf.1 hw
    exact mem_latticeOf.2 ⟨-a, b, by rw [← hab]; ext <;> simp⟩

/-- The exact statement of `_column_hermite_normal_form`: the triple
`(h₁₁, h₁₂, g)` the implementation computes from the `gcd`, the determinant and
a Bezout pair spans the column lattice it was given. -/
theorem latticeOf_columnHnf {g x y d h11 h12 : ℤ} (hg : g = (Int.gcd m10 m11 : ℤ))
    (hgpos : 0 < g) (hbez : x * m10 + y * m11 = g) (hd : d = m00 * m11 - m01 * m10)
    (hdne : d ≠ 0) (hh11 : h11 = |d| / g) (hh12 : h12 = (x * m00 + y * m01) % h11) :
    0 < h11 ∧ latticeOf (h11, 0) (h12, g) = latticeOf (m00, m10) (m01, m11) := by
  have hgne : g ≠ 0 := ne_of_gt hgpos
  have hgd : g ∣ d := by
    rw [hd, hg]
    exact dvd_sub (Dvd.dvd.mul_left (Int.gcd_dvd_right m10 m11) m00)
      (Dvd.dvd.mul_left (Int.gcd_dvd_left m10 m11) m01)
  obtain ⟨e, he⟩ := hgd
  have hediv : d / g = e := by rw [he, Int.mul_ediv_cancel_left _ hgne]
  have habs : |d| / g = |e| := by
    rw [he, abs_mul, abs_of_pos hgpos, Int.mul_ediv_cancel_left _ hgne]
  have hene : e ≠ 0 := by
    rintro rfl
    exact hdne (by simpa using he)
  refine ⟨by rw [hh11, habs]; exact abs_pos.mpr hene, ?_⟩
  have hreduce : ((h12, g) : ℤ × ℤ) = (x * m00 + y * m01, g)
      - ((x * m00 + y * m01) / h11) • (h11, 0) := by
    have := Int.emod_add_mul_ediv (x * m00 + y * m01) h11
    ext
    · simp only [Prod.fst_sub, Prod.smul_fst, smul_eq_mul]
      rw [hh12]
      linarith [this]
    · simp
  rw [hreduce, latticeOf_reduce]
  have hbase : latticeOf (d / g, 0) (x * m00 + y * m01, g) = latticeOf (m00, m10) (m01, m11) :=
    latticeOf_eq_hnf hg hgpos hbez hd
  rcases abs_choice e with hcase | hcase
  · have : h11 = e := by rw [hh11, habs, hcase]
    rw [this, ← hediv]
    exact hbase
  · have : h11 = -e := by rw [hh11, habs, hcase]
    rw [this]
    have hneg : ((-e, 0) : ℤ × ℤ) = -((e, 0) : ℤ × ℤ) := by simp
    rw [hneg, latticeOf_neg_left, ← hediv]
    exact hbase

end Hnf

/-! ## The box is a transversal -/

/-- The translations the builder enumerates: `0 ≤ x < h₁₁` and `0 ≤ y < h₂₂`. -/
def hnfBox (h11 h22 : ℤ) : Finset (ℤ × ℤ) := Finset.Ico 0 h11 ×ˢ Finset.Ico 0 h22

theorem mem_hnfBox {h11 h22 : ℤ} {p : ℤ × ℤ} :
    p ∈ hnfBox h11 h22 ↔ (0 ≤ p.1 ∧ p.1 < h11) ∧ (0 ≤ p.2 ∧ p.2 < h22) := by
  simp [hnfBox, Finset.mem_product, Finset.mem_Ico]

theorem card_hnfBox (h11 h22 : ℤ) :
    (hnfBox h11 h22).card = h11.toNat * h22.toNat := by
  simp [hnfBox]

/-- Every translation is congruent to exactly one point of the box: the
enumeration produces every image once and only once. -/
theorem existsUnique_mem_hnfBox {h11 h12 h22 : ℤ} (h1 : 0 < h11) (h2 : 0 < h22) (w : ℤ × ℤ) :
    ∃! p : ℤ × ℤ, p ∈ hnfBox h11 h22 ∧ w - p ∈ latticeOf (h11, 0) (h12, h22) := by
  classical
  set b : ℤ := w.2 / h22 with hb
  set y1 : ℤ := w.2 % h22 with hy1
  set a : ℤ := (w.1 - b * h12) / h11 with ha
  set x1 : ℤ := (w.1 - b * h12) % h11 with hx1
  refine ⟨(x1, y1), ⟨?_, ?_⟩, ?_⟩
  · refine mem_hnfBox.2 ⟨⟨Int.emod_nonneg _ (ne_of_gt h1), Int.emod_lt_of_pos _ h1⟩,
      ⟨Int.emod_nonneg _ (ne_of_gt h2), Int.emod_lt_of_pos _ h2⟩⟩
  · refine mem_latticeOf.2 ⟨a, b, ?_⟩
    have hfst : a * h11 + b * h12 = w.1 - x1 := by
      have := Int.mul_ediv_add_emod (w.1 - b * h12) h11
      rw [ha, hx1]
      linarith [this]
    have hsnd : a * 0 + b * h22 = w.2 - y1 := by
      have := Int.mul_ediv_add_emod w.2 h22
      rw [hb, hy1]
      linarith [this]
    ext
    · simpa using hfst
    · simpa using hsnd
  · rintro ⟨u, v⟩ ⟨hmem, hlat⟩
    have hcong : ((x1, y1) : ℤ × ℤ) - (u, v) ∈ latticeOf (h11, 0) (h12, h22) := by
      have hx : w - (u, v) ∈ latticeOf (h11, 0) (h12, h22) := hlat
      have hy : w - (x1, y1) ∈ latticeOf (h11, 0) (h12, h22) := by
        refine mem_latticeOf.2 ⟨a, b, ?_⟩
        have hfst : a * h11 + b * h12 = w.1 - x1 := by
          have := Int.mul_ediv_add_emod (w.1 - b * h12) h11
          rw [ha, hx1]
          linarith [this]
        have hsnd : a * 0 + b * h22 = w.2 - y1 := by
          have := Int.mul_ediv_add_emod w.2 h22
          rw [hb, hy1]
          linarith [this]
        ext
        · simpa using hfst
        · simpa using hsnd
      simpa [sub_sub_sub_cancel_left] using (Submodule.sub_mem _ hx hy)
    obtain ⟨s, t, hst⟩ := mem_latticeOf.1 hcong
    have hsnd : t * h22 = y1 - v := by
      have := congrArg Prod.snd hst
      simpa using this
    have hfst : s * h11 + t * h12 = x1 - u := by
      have := congrArg Prod.fst hst
      simpa using this
    obtain ⟨⟨hu0, hu1⟩, hv0, hv1⟩ := mem_hnfBox.1 hmem
    have hy1b : 0 ≤ y1 ∧ y1 < h22 := ⟨Int.emod_nonneg _ (ne_of_gt h2), Int.emod_lt_of_pos _ h2⟩
    have hx1b : 0 ≤ x1 ∧ x1 < h11 := ⟨Int.emod_nonneg _ (ne_of_gt h1), Int.emod_lt_of_pos _ h1⟩
    have ht : t = 0 := by
      rcases lt_trichotomy t 0 with hneg | hzero | hpos
      · have : t * h22 ≤ -h22 := by nlinarith
        omega
      · exact hzero
      · have : h22 ≤ t * h22 := by nlinarith
        omega
    have hs : s = 0 := by
      rw [ht] at hfst
      simp at hfst
      rcases lt_trichotomy s 0 with hneg | hzero | hpos
      · have : s * h11 ≤ -h11 := by nlinarith
        omega
      · exact hzero
      · have : h11 ≤ s * h11 := by nlinarith
        omega
    rw [ht] at hsnd
    rw [hs, ht] at hfst
    simp at hfst hsnd
    have hu : u = x1 := by omega
    have hv : v = y1 := by omega
    simp [hu, hv]

/-- The number of images of each atom is the index of the supercell. -/
theorem hnf_card_eq_abs_det {h11 h22 d : ℤ} (h1 : 0 < h11) (h2 : 0 < h22)
    (hdet : h11 * h22 = |d|) : ((hnfBox h11 h22).card : ℤ) = |d| := by
  rw [card_hnfBox]
  push_cast [Int.toNat_of_nonneg h1.le, Int.toNat_of_nonneg h2.le]
  exact hdet

end Cellstine
