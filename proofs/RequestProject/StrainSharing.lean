import Mathlib

/-!
# Strain budgets and optimal strain sharing

`moire find` takes two nonnegative principal logarithmic-strain budgets,
`--top-strain` and `--bottom-strain`, and reports for each accepted candidate a
*relative* principal strain together with the per-layer strains that realise it.
Two facts justify that arrangement, and both are proved here.

## Main results

* `Cellstine.exists_strain_split_iff` — a relative logarithmic strain `h` can be
  realised by some admissible pair of layer strains exactly when
  `|h| ≤ topBudget + bottomBudget`.  This is why the Gram join is run with the
  *sum* of the two budgets.
* `Cellstine.isLeast_shared_strain` — among all splits of `h`, the proportional
  split `h · Eₜ / (Eₜ + E_b)`, `-h · E_b / (Eₜ + E_b)` minimises the largest
  budget fraction used by either layer, and the minimum value is
  `|h| / (Eₜ + E_b)`.
* `Cellstine.shared_strain_admissible` — the optimal split is admissible
  whenever `|h| ≤ Eₜ + E_b`.
-/

namespace Cellstine

/-- Layer strains that combine to the relative logarithmic strain `h` while
respecting the two budgets. -/
def AdmissibleSplit (topBudget bottomBudget h topStrain bottomStrain : ℝ) : Prop :=
  |topStrain| ≤ topBudget ∧ |bottomStrain| ≤ bottomBudget ∧ topStrain - bottomStrain = h

/-- **The joint budget is the sum of the budgets.** -/
theorem exists_strain_split_iff {topBudget bottomBudget h : ℝ} (ht : 0 ≤ topBudget)
    (hb : 0 ≤ bottomBudget) :
    (∃ topStrain bottomStrain,
        AdmissibleSplit topBudget bottomBudget h topStrain bottomStrain) ↔
      |h| ≤ topBudget + bottomBudget := by
  constructor
  · rintro ⟨s, t, hs, htb, hst⟩
    calc |h| = |s - t| := by rw [hst]
      _ ≤ |s| + |t| := abs_sub _ _
      _ ≤ topBudget + bottomBudget := add_le_add hs htb
  · intro hle
    rcases eq_or_lt_of_le (add_nonneg ht hb) with hzero | hpos
    · refine ⟨0, 0, by simpa using ht, by simpa using hb, ?_⟩
      have : |h| ≤ 0 := hle.trans_eq hzero.symm
      simpa using (abs_nonpos_iff.mp this).symm
    · refine ⟨h * topBudget / (topBudget + bottomBudget),
        -(h * bottomBudget / (topBudget + bottomBudget)), ?_, ?_, ?_⟩
      · rw [abs_div, abs_mul, abs_of_nonneg ht, abs_of_pos hpos]
        rw [div_le_iff₀ hpos]
        nlinarith [hle, ht, hb, abs_nonneg h]
      · rw [abs_neg, abs_div, abs_mul, abs_of_nonneg hb, abs_of_pos hpos]
        rw [div_le_iff₀ hpos]
        nlinarith [hle, ht, hb, abs_nonneg h]
      · field_simp
        ring

/-- The proportional split is admissible whenever the relative strain fits in the
joint budget. -/
theorem shared_strain_admissible {topBudget bottomBudget h : ℝ} (ht : 0 < topBudget)
    (hb : 0 < bottomBudget) (hle : |h| ≤ topBudget + bottomBudget) :
    AdmissibleSplit topBudget bottomBudget h (h * topBudget / (topBudget + bottomBudget))
      (-(h * bottomBudget / (topBudget + bottomBudget))) := by
  have hpos : 0 < topBudget + bottomBudget := by linarith
  refine ⟨?_, ?_, ?_⟩
  · rw [abs_div, abs_mul, abs_of_pos ht, abs_of_pos hpos, div_le_iff₀ hpos]
    nlinarith [hle, ht.le, hb.le, abs_nonneg h]
  · rw [abs_neg, abs_div, abs_mul, abs_of_pos hb, abs_of_pos hpos, div_le_iff₀ hpos]
    nlinarith [hle, ht.le, hb.le, abs_nonneg h]
  · field_simp
    ring

/-- The largest fraction of its own budget that either layer has to spend. -/
noncomputable def budgetLoad (topBudget bottomBudget topStrain bottomStrain : ℝ) : ℝ :=
  max (|topStrain| / topBudget) (|bottomStrain| / bottomBudget)

/-- **Optimal strain sharing.**  Splitting the relative logarithmic strain in
proportion to the budgets minimises the worst per-layer budget load, and the
optimum equals `|h| / (Eₜ + E_b)`.  This is the sharing rule that `moire find`
records for every accepted candidate. -/
theorem isLeast_shared_strain {topBudget bottomBudget h : ℝ} (ht : 0 < topBudget)
    (hb : 0 < bottomBudget) :
    IsLeast {m : ℝ | ∃ topStrain bottomStrain, topStrain - bottomStrain = h ∧
        m = budgetLoad topBudget bottomBudget topStrain bottomStrain}
      (|h| / (topBudget + bottomBudget)) := by
  have hpos : 0 < topBudget + bottomBudget := by linarith
  constructor
  · refine ⟨h * topBudget / (topBudget + bottomBudget),
      -(h * bottomBudget / (topBudget + bottomBudget)), by field_simp; ring, ?_⟩
    have h1 : |h * topBudget / (topBudget + bottomBudget)| / topBudget
        = |h| / (topBudget + bottomBudget) := by
      rw [abs_div, abs_mul, abs_of_pos ht, abs_of_pos hpos]
      field_simp
    have h2 : |(-(h * bottomBudget / (topBudget + bottomBudget)))| / bottomBudget
        = |h| / (topBudget + bottomBudget) := by
      rw [abs_neg, abs_div, abs_mul, abs_of_pos hb, abs_of_pos hpos]
      field_simp
    rw [budgetLoad, h1, h2, max_self]
  · rintro m ⟨s, t, hst, rfl⟩
    have hs : |s| / topBudget ≤ budgetLoad topBudget bottomBudget s t := le_max_left _ _
    have htt : |t| / bottomBudget ≤ budgetLoad topBudget bottomBudget s t := le_max_right _ _
    have hs' : |s| ≤ budgetLoad topBudget bottomBudget s t * topBudget :=
      (div_le_iff₀ ht).mp hs
    have ht' : |t| ≤ budgetLoad topBudget bottomBudget s t * bottomBudget :=
      (div_le_iff₀ hb).mp htt
    have : |h| ≤ budgetLoad topBudget bottomBudget s t * (topBudget + bottomBudget) := by
      calc |h| = |s - t| := by rw [hst]
        _ ≤ |s| + |t| := abs_sub _ _
        _ ≤ budgetLoad topBudget bottomBudget s t * topBudget
              + budgetLoad topBudget bottomBudget s t * bottomBudget := add_le_add hs' ht'
        _ = budgetLoad topBudget bottomBudget s t * (topBudget + bottomBudget) := by ring
    exact (div_le_iff₀ hpos).mpr this

end Cellstine
