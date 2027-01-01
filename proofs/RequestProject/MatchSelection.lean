import Mathlib
import RequestProject.LagrangeGauss
import RequestProject.ParetoFront
import RequestProject.MatchAngle

/-!
# What the match search may leave out

The search of version 3.2.0 discards matches before it pairs them and, when a limited list is
asked for, whole ranges of cells.  This file proves that each of those cuts is safe.

* `Cellstine.Fold.norm_le_magnitude_add`, `Cellstine.Fold.magnitude_mem_window` — keeping only
  the matches whose angle is nearly as small as its symmetry images, or nearly inside the
  requested twist window, keeps every match of the representative that is reported.
* `Cellstine.matchAngle_rotate` — a rotation shared by both layers leaves the match angle alone,
  so the first edge may be taken from one representative of each orbit.
* `Cellstine.arg_mem_of_reduced` — the second edge of a reduced right-handed cell lies between
  60° and 120° from the first.
* `Cellstine.sqrt_three_mul_le_area`, `Cellstine.long_edge_sq_le` — a reduced cell of bounded
  area and aspect ratio has bounded edges.
* `Cellstine.top_cells_le` — a limit on the atoms of both layers limits the top cell.
* `Cellstine.Pareto.isRecord_iff_of_cap` — the size–strain front is the front of the small cells
  followed by that of the larger cells strained less than all of them.
* `Cellstine.Pareto.lt_of_few_before` — when enough cells are below the size limit, the smallest
  ones are all there.
-/

namespace Cellstine

open Matrix

/-! ### Folding the twist by the layer symmetries -/

namespace Fold

variable {A ι : Type*} [SeminormedAddCommGroup A] [Fintype ι] [Nonempty ι]

/-- The smallest magnitude among the images of an angle. -/
noncomputable def magnitude (g : ι → A → A) (x : A) : ℝ :=
  Finset.univ.inf' Finset.univ_nonempty fun i => ‖g i x‖

theorem magnitude_le_add {g : ι → A → A} (hg : ∀ i x y, ‖g i x - g i y‖ = ‖x - y‖) (x y : A) :
    magnitude g x ≤ magnitude g y + ‖x - y‖ := by
  obtain ⟨i, -, hi⟩ := Finset.exists_mem_eq_inf' (Finset.univ_nonempty (α := ι))
    fun i => ‖g i y‖
  have h1 : magnitude g x ≤ ‖g i x‖ := Finset.inf'_le _ (Finset.mem_univ i)
  have h2 : ‖g i x‖ ≤ ‖g i y‖ + ‖g i x - g i y‖ := by
    have := norm_add_le (g i y) (g i x - g i y)
    rwa [add_sub_cancel] at this
  have h3 : magnitude g y = ‖g i y‖ := hi
  rw [hg] at h2
  linarith

/-- The folded magnitude changes no faster than the angle. -/
theorem abs_magnitude_sub_le {g : ι → A → A} (hg : ∀ i x y, ‖g i x - g i y‖ = ‖x - y‖) (x y : A) :
    |magnitude g x - magnitude g y| ≤ ‖x - y‖ := by
  rw [abs_le]
  have h1 := magnitude_le_add hg x y
  have h2 := magnitude_le_add hg y x
  rw [norm_sub_rev] at h2
  constructor <;> linarith

/-- `t` is the reported twist, the smallest of its images; `a` is the angle of one of its
matches, within `s` of it.  Then `a` passes the test of the search. -/
theorem norm_le_magnitude_add {g : ι → A → A} (hg : ∀ i x y, ‖g i x - g i y‖ = ‖x - y‖)
    {a t : A} {s : ℝ} (ht : ‖t‖ = magnitude g t) (h : ‖a - t‖ ≤ s) :
    ‖a‖ ≤ magnitude g a + 2 * s := by
  have h1 := magnitude_le_add hg t a
  rw [norm_sub_rev] at h1
  have h2 := norm_add_le t (a - t)
  rw [add_sub_cancel] at h2
  linarith

/-- A twist inside the requested window has its matches inside the window widened by `s`. -/
theorem magnitude_mem_window {g : ι → A → A} (hg : ∀ i x y, ‖g i x - g i y‖ = ‖x - y‖)
    {a t : A} {s lo hi : ℝ} (hlo : lo ≤ magnitude g t) (hhi : magnitude g t ≤ hi)
    (h : ‖a - t‖ ≤ s) : lo - s ≤ magnitude g a ∧ magnitude g a ≤ hi + s := by
  have := abs_le.1 (abs_magnitude_sub_le hg a t)
  constructor <;> linarith

end Fold

/-- The images used above, a reflection or rotation of the circle of angles, keep distances. -/
theorem angle_image_isometry (o x y : Real.Angle) :
    ‖(x + o) - (y + o)‖ = ‖x - y‖ ∧ ‖(-x + o) - (-y + o)‖ = ‖x - y‖ := by
  constructor
  · congr 1; abel
  · rw [← norm_neg]; congr 1; abel

/-- With a mirror the reported twist is not negative, so its matches are at least `-s`. -/
theorem neg_le_of_near_nonneg {a t s : ℝ} (ht : 0 ≤ t) (h : |a - t| ≤ s) : -s ≤ a := by
  have := (abs_le.1 h).1
  linarith

/-- Turning both vectors of a match by the same rotation leaves its angle alone. -/
theorem matchAngle_rotate {p q p' q' : Fin 2 → ℝ} {u : ℂ} (hu : u ≠ 0)
    (hp : plane p' = u * plane p) (hq : plane q' = u * plane q) :
    matchAngle p' q' = matchAngle p q := by
  rw [matchAngle, matchAngle, hp, hq, mul_div_mul_left _ _ hu]

/-! ### Reduced cells -/

/-- In a reduced right-handed cell the second edge is between 60° and 120° from the first. -/
theorem arg_mem_of_reduced {z₁ z₂ : ℂ} (h₁ : z₁ ≠ 0) (him : 0 < (z₂ / z₁).im)
    (hred : 2 * |(z₂ / z₁).re| ≤ 1) (hle : ‖z₁‖ ≤ ‖z₂‖) :
    Real.pi / 3 ≤ (z₂ / z₁).arg ∧ (z₂ / z₁).arg ≤ 2 * Real.pi / 3 := by
  set z := z₂ / z₁
  have hz1 : 1 ≤ ‖z‖ := by
    simp only [z, norm_div]
    rwa [one_le_div (norm_pos_iff.2 h₁)]
  have hz0 : 0 < ‖z‖ := by linarith
  have hne : z ≠ 0 := norm_pos_iff.1 hz0
  have hre : |z.re / ‖z‖| ≤ 1 / 2 := by
    rw [abs_div, abs_of_pos hz0, div_le_iff₀ hz0]
    linarith
  rw [abs_le] at hre
  rw [Complex.arg_of_im_nonneg_of_ne_zero him.le hne]
  constructor
  · rw [← Real.arccos_cos (by positivity) (by linarith [Real.pi_pos] : Real.pi / 3 ≤ Real.pi),
      Real.cos_pi_div_three]
    exact Real.arccos_le_arccos hre.2
  · have hcos : Real.arccos (-(1 / 2)) = 2 * Real.pi / 3 := by
      rw [Real.arccos_neg, ← Real.cos_pi_div_three,
        Real.arccos_cos (by positivity) (by linarith [Real.pi_pos])]
      ring
    rw [← hcos]
    exact Real.arccos_le_arccos (by linarith [hre.1])

/-- The area of a reduced cell is at least `√3/2` of the product of its edges.  `A`, `C` are the
squared edges and `B` their scalar product. -/
theorem sqrt_three_mul_le_area {a c B area : ℝ} (ha : 0 ≤ a) (hac : a ≤ c)
    (hred : 2 * |B| ≤ a ^ 2) (harea : 0 ≤ area) (hdet : area ^ 2 = a ^ 2 * c ^ 2 - B ^ 2) :
    √3 / 2 * (a * c) ≤ area := by
  have hc : 0 ≤ c := ha.trans hac
  refine le_of_sq_le_sq ?_ harea |>.trans le_rfl
  rw [mul_pow, div_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 3), hdet]
  have hB : (2 * |B|) ^ 2 ≤ (a * c) ^ 2 := by
    refine pow_le_pow_left₀ (by positivity) (hred.trans ?_) 2
    nlinarith
  rw [mul_pow, sq_abs] at hB
  nlinarith

/-- A reduced cell of bounded area and aspect ratio has a bounded long edge. -/
theorem long_edge_sq_le {a c B area ratio : ℝ} (ha : 0 ≤ a) (hac : a ≤ c)
    (hred : 2 * |B| ≤ a ^ 2) (harea : 0 ≤ area) (hdet : area ^ 2 = a ^ 2 * c ^ 2 - B ^ 2)
    (hratio : c ≤ ratio * a) (h0 : 0 ≤ ratio) : c ^ 2 ≤ area * ratio * 2 / √3 := by
  have h1 := sqrt_three_mul_le_area ha hac hred harea hdet
  have h3 : 0 < √3 := by positivity
  have hc : 0 ≤ c := ha.trans hac
  rw [le_div_iff₀ h3]
  have h2 : c ^ 2 ≤ ratio * (a * c) := by nlinarith
  have h4 := mul_le_mul_of_nonneg_left h1 h0
  nlinarith [mul_le_mul_of_nonneg_right h2 h3.le]

/-- Atoms in both layers limit the top cell: `m`, `n` count the primitive cells of each layer
and `At`, `Ab` are their areas. -/
theorem top_cells_le {m n At Ab lo atomsTop atomsBottom limit : ℝ} (hAb : 0 < Ab) (hAt : 0 < At)
    (hlo : 0 < lo) (htop : 0 < atomsTop) (hbottom : 0 ≤ atomsBottom)
    (harea : lo * (m * At) ≤ n * Ab) (h : m * atomsTop + n * atomsBottom ≤ limit) :
    m ≤ limit / (atomsTop + atomsBottom * lo * At / Ab) := by
  have hden : 0 < atomsTop + atomsBottom * lo * At / Ab := by positivity
  rw [le_div_iff₀ hden]
  have hn : m * (lo * At / Ab) ≤ n := by
    rw [← mul_div_assoc, div_le_iff₀ hAb]
    linarith
  calc m * (atomsTop + atomsBottom * lo * At / Ab)
      = m * atomsTop + m * (lo * At / Ab) * atomsBottom := by ring
    _ ≤ m * atomsTop + n * atomsBottom := by gcongr
    _ ≤ limit := h

/-! ### The limited list -/

namespace Pareto

variable {α : Type*} [LinearOrder α] {n : ℕ} {f s : Fin n → α}

/-- **The front in two searches.**  `f` is the size, `s` the strain, `cap` the size up to which
every cell was listed, and `best` the smallest strain among those.  A listed cell is on the
front exactly when it beats the listed cells before it.  A larger one is on the front exactly
when it is strained less than `best` and beats the larger cells before it that are themselves
strained less than `best`; so a second search with no more strain than `best` finds them all. -/
theorem isRecord_iff_of_cap {cap best : α} (hbest : ∀ j, f j ≤ cap → best ≤ s j)
    (hmin : ∃ j, f j ≤ cap ∧ s j = best) (i : Fin n) :
    IsRecord f s i ↔
      (f i ≤ cap ∧ ∀ j, f j ≤ cap → Before f s j i → s i < s j) ∨
      (cap < f i ∧ s i < best ∧
        ∀ j, cap < f j → s j < best → Before f s j i → s i < s j) := by
  constructor
  · intro h
    rcases le_or_gt (f i) cap with hi | hi
    · exact Or.inl ⟨hi, fun j _ hb => h j hb⟩
    · obtain ⟨j, hj, hjs⟩ := hmin
      refine Or.inr ⟨hi, ?_, fun j _ _ hb => h j hb⟩
      rw [← hjs]
      exact h j (before_iff.2 (Or.inl (lt_of_le_of_lt hj hi)))
  · rintro (⟨hi, h⟩ | ⟨hi, hlt, h⟩) j hb
    · exact h j ((first_le_of_before hb).trans hi) hb
    · rcases le_or_gt (f j) cap with hj | hj
      · exact lt_of_lt_of_le hlt (hbest j hj)
      · rcases lt_or_ge (s j) best with hs | hs
        · exact h j hj hs hb
        · exact lt_of_lt_of_le hlt hs

/-- If fewer than `count` cells come before `i`, and at least `count` cells are within the size
limit, then `i` is within it too. -/
theorem lt_of_few_before {cap : α} {count : ℕ}
    (henough : count ≤ (Finset.univ.filter fun j => f j ≤ cap).card) {i : Fin n}
    (hfew : (predecessors f s i).card < count) : f i ≤ cap := by
  by_contra hi
  push_neg at hi
  have hsub : (Finset.univ.filter fun j => f j ≤ cap) ⊆ predecessors f s i := by
    intro j hj
    rw [mem_predecessors]
    exact before_iff.2 (Or.inl (lt_of_le_of_lt (Finset.mem_filter.1 hj).2 hi))
  exact absurd (henough.trans (Finset.card_le_card hsub)) (not_le.2 hfew)

end Pareto

end Cellstine
