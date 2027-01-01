import Mathlib
import RequestProject.PeriodicGeometry
import RequestProject.LayerHeights

/-!
# What a placement height guarantees, and what the contact distance measures

`adsorbate/placement/operations.py` puts a molecule on a substrate by asking for
a *height*: the molecule is translated along the outward surface normal until its
lowest atom sits that far above the chosen adsorption site.  That is a statement
about one direction only, so on its own it says nothing about how close the
molecule actually comes to the substrate -- the quantity a plane-wave calculation
cares about.  `core/contacts.py` measures that closest approach, over the
periodic images as well, and this file is what the two numbers mean.

## Main results

* `Cellstine.placedHeights_inf'` — the translation the placement applies puts the
  lowest atom exactly at the requested height, so the height is attained and not
  merely approached.
* `Cellstine.height_le_euclidDist` — an atom at least `h` above the site plane is
  at least `h` away from anything at or below that plane.  So for a substrate
  that does not rise above its own adsorption site the requested height is a
  *guaranteed clearance*: the true contact distance can only be larger.
* `Cellstine.height_le_contactDistance` — the same statement for the reported
  minimum over all molecule/substrate pairs.
* `Cellstine.euclidDist_offset_eq_sqrt`, `Cellstine.lt_euclidDist_offset` — an
  atom that is `h` above the plane and `d` to one side is `√(h² + d²)` away, which
  is strictly more than `h`.  This is why a hollow-site placement at height `h`
  reports a contact distance larger than `h`, and why the contact distance has to
  be measured rather than inferred from the height.
* `Cellstine.euclidDist_orthogonal_add` — the placement is a rigid motion: a
  rotation followed by a translation changes no distance inside the molecule.
* `Cellstine.sub_euclidDist_le_euclidDist_add`,
  `Cellstine.lt_euclidDist_add_of_lt` — the bounds behind the self-image search:
  an image translated by `t` is at least `‖t‖ - D` away from a molecule of
  diameter `D`, so translations longer than `U + D` cannot beat a candidate `U`
  and the enumeration may stop there.
* `Cellstine.molecule_image_separation` — a molecule whose diameter is smaller
  than the shortest lattice translation cannot touch its own periodic image.
-/

namespace Cellstine

open Finset Matrix

variable {n : ℕ}

/-! ## Distances between coordinate vectors -/

/-- The Euclidean distance between two coordinate vectors. -/
noncomputable def euclidDist (u v : Fin n → ℝ) : ℝ := euclidNorm (u - v)

-- ``euclidNorm_eq_norm`` -- the identification with the norm of
-- ``EuclideanSpace ℝ (Fin n)`` -- comes from `RequestProject.PeriodicGeometry`.

lemma euclidNorm_add_le (u v : Fin n → ℝ) :
    euclidNorm (u + v) ≤ euclidNorm u + euclidNorm v := by
  simp only [euclidNorm_eq_norm]
  simpa using norm_add_le (WithLp.toLp 2 u : EuclideanSpace ℝ (Fin n)) (WithLp.toLp 2 v)

lemma euclidNorm_neg (v : Fin n → ℝ) : euclidNorm (-v) = euclidNorm v := by
  simp [euclidNorm]

lemma euclidDist_nonneg (u v : Fin n → ℝ) : 0 ≤ euclidDist u v := euclidNorm_nonneg _

lemma euclidDist_comm (u v : Fin n → ℝ) : euclidDist u v = euclidDist v u := by
  rw [euclidDist, euclidDist, ← euclidNorm_neg (u - v)]
  simp

lemma euclidDist_triangle (u v w : Fin n → ℝ) :
    euclidDist u w ≤ euclidDist u v + euclidDist v w := by
  have hsplit : u - w = (u - v) + (v - w) := by abel
  rw [euclidDist, hsplit]
  exact euclidNorm_add_le _ _

/-- The square of the length is the dot product of a vector with itself. -/
lemma euclidNorm_sq (v : Fin n → ℝ) : euclidNorm v ^ 2 = v ⬝ᵥ v := by
  have hnn : (0:ℝ) ≤ ∑ i, v i ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  rw [euclidNorm, Real.sq_sqrt hnn]
  simp [dotProduct, sq]

/-- A unit vector has unit dot product with itself. -/
lemma dot_self_of_euclidNorm_one {u : Fin n → ℝ} (hu : euclidNorm u = 1) : u ⬝ᵥ u = 1 := by
  have hsq := euclidNorm_sq u
  rw [hu] at hsq
  simpa using hsq.symm

/-- The component of a displacement along a unit vector never exceeds the
distance itself: measuring along the surface normal can only *under*state how far
apart two atoms are. -/
lemma abs_dot_le_euclidDist {u : Fin n → ℝ} (hu : euclidNorm u = 1) (x y : Fin n → ℝ) :
    |(x - y) ⬝ᵥ u| ≤ euclidDist x y := by
  have hcs := abs_dot_le_euclidNorm_mul (x - y) u
  simpa [dotProduct, euclidDist, hu] using hcs

/-! ## Heights above the surface plane -/

/-- The height of the point `x` above the origin plane, measured along the unit
normal `u`.  This is the coordinate `adsorbate/placement/operations.py` translates
along, and the one `interface/surface` measures its adsorption sites in. -/
def normalHeight (u x : Fin n → ℝ) : ℝ := x ⬝ᵥ u

lemma normalHeight_add_smul {u : Fin n → ℝ} (hu : euclidNorm u = 1) (x : Fin n → ℝ) (t : ℝ) :
    normalHeight u (x + t • u) = normalHeight u x + t := by
  rw [normalHeight, normalHeight, add_dotProduct, smul_dotProduct,
    dot_self_of_euclidNorm_one hu, smul_eq_mul, mul_one]

/-- Adding a constant to every entry adds it to the minimum. -/
lemma inf'_add_const {ι : Type*} (s : Finset ι) (hs : s.Nonempty) (f : ι → ℝ) (c : ℝ) :
    (s.inf' hs fun i => f i + c) = s.inf' hs f + c := by
  classical
  induction hs using Finset.Nonempty.cons_induction with
  | singleton => simp
  | cons a t ha ht ih =>
      rw [Finset.inf'_cons (H := ht), Finset.inf'_cons (H := ht), ih, min_add_add_right]

variable {ι : Type*} [Fintype ι]

/-- The heights of the molecule after the placement translation: every atom is
lifted by the same amount, chosen so that the lowest one lands at `target`. -/
noncomputable def placedHeights (u : Fin n → ℝ) (p : ι → Fin n → ℝ)
    (hι : (univ : Finset ι).Nonempty) (target : ℝ) : ι → ℝ :=
  fun i => normalHeight u
    (p i + (target - univ.inf' hι fun k => normalHeight u (p k)) • u)

/-- **The requested height is attained exactly.**  After the translation the
lowest atom of the molecule sits at the requested height above the site, so the
number the run reports is the height the structure really has. -/
theorem placedHeights_inf' {u : Fin n → ℝ} (hu : euclidNorm u = 1) (p : ι → Fin n → ℝ)
    (hι : (univ : Finset ι).Nonempty) (target : ℝ) :
    univ.inf' hι (placedHeights u p hι target) = target := by
  have hshift : (placedHeights u p hι target)
      = fun i => normalHeight u (p i) + (target - univ.inf' hι fun k => normalHeight u (p k)) := by
    funext i
    simpa [placedHeights] using normalHeight_add_smul hu (p i) _
  rw [hshift, inf'_add_const]
  ring

/-! ## What the height guarantees -/

/-- **A height is a clearance.**  An atom at least `h` above the site plane is at
least `h` away from every atom at or below that plane, so on a substrate that
does not rise above its own adsorption site the requested height is a lower bound
for the true closest approach. -/
theorem height_le_euclidDist {u : Fin n → ℝ} (hu : euclidNorm u = 1) {x q : Fin n → ℝ}
    {level h : ℝ} (hq : normalHeight u q ≤ level)
    (hx : level + h ≤ normalHeight u x) :
    h ≤ euclidDist x q := by
  have hdot : (x - q) ⬝ᵥ u = normalHeight u x - normalHeight u q := by
    rw [sub_dotProduct]; rfl
  have hge : h ≤ (x - q) ⬝ᵥ u := by
    rw [hdot]; linarith
  calc h ≤ (x - q) ⬝ᵥ u := hge
    _ ≤ |(x - q) ⬝ᵥ u| := le_abs_self _
    _ ≤ euclidDist x q := abs_dot_le_euclidDist hu x q

/-- The closest approach between two finite groups of atoms: the number
`core/contacts.py` reports next to a generated structure. -/
noncomputable def contactDistance {κ : Type*} [Fintype κ] (p : ι → Fin n → ℝ)
    (q : κ → Fin n → ℝ) (hι : (univ : Finset ι).Nonempty) (hκ : (univ : Finset κ).Nonempty) : ℝ :=
  univ.inf' hι fun i => univ.inf' hκ fun j => euclidDist (p i) (q j)

/-- **The reported contact distance is at least the requested height.**  With
every substrate atom at or below the site plane and every molecule atom at least
`h` above it, no pair can be closer than `h`. -/
theorem height_le_contactDistance {κ : Type*} [Fintype κ] {u : Fin n → ℝ}
    (hu : euclidNorm u = 1) {p : ι → Fin n → ℝ} {q : κ → Fin n → ℝ}
    (hι : (univ : Finset ι).Nonempty) (hκ : (univ : Finset κ).Nonempty)
    {level h : ℝ}
    (hsub : ∀ j, normalHeight u (q j) ≤ level)
    (hmol : ∀ i, level + h ≤ normalHeight u (p i)) :
    h ≤ contactDistance p q hι hκ :=
  Finset.le_inf' hι _ fun i _ =>
    Finset.le_inf' hκ _ fun j _ => height_le_euclidDist hu (hsub j) (hmol i)

/-! ## Why the contact distance is not the height -/

/-- An atom `h` above the plane and `d` to one side of a substrate atom is
`√(h² + d²)` away from it. -/
theorem euclidDist_offset_eq_sqrt {u w : Fin n → ℝ} (hu : euclidNorm u = 1)
    (hw : euclidNorm w = 1) (horth : u ⬝ᵥ w = 0) (q : Fin n → ℝ) (h d : ℝ) :
    euclidDist (q + h • u + d • w) q = Real.sqrt (h ^ 2 + d ^ 2) := by
  have hdiff : (q + h • u + d • w) - q = h • u + d • w := by abel
  have hwu : w ⬝ᵥ u = 0 := by rw [dotProduct_comm]; exact horth
  have hsq : euclidNorm (h • u + d • w) ^ 2 = h ^ 2 + d ^ 2 := by
    rw [euclidNorm_sq]
    simp [add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul,
      dot_self_of_euclidNorm_one hu, dot_self_of_euclidNorm_one hw, horth, hwu]
    ring
  rw [euclidDist, hdiff, ← hsq, Real.sqrt_sq (euclidNorm_nonneg _)]

/-- **A sideways offset costs distance.**  A molecule placed at height `h` over a
hollow or bridge site is strictly further than `h` from the atoms that surround
the site, so the contact distance the run reports is larger than the height it
was asked for. -/
theorem lt_euclidDist_offset {u w : Fin n → ℝ} (hu : euclidNorm u = 1)
    (hw : euclidNorm w = 1) (horth : u ⬝ᵥ w = 0) (q : Fin n → ℝ) {h d : ℝ}
    (hh : 0 ≤ h) (hd : d ≠ 0) :
    h < euclidDist (q + h • u + d • w) q := by
  rw [euclidDist_offset_eq_sqrt hu hw horth q h d]
  have hpos : 0 < d ^ 2 := by positivity
  calc h = Real.sqrt (h ^ 2) := (Real.sqrt_sq hh).symm
    _ < Real.sqrt (h ^ 2 + d ^ 2) := Real.sqrt_lt_sqrt (by positivity) (by linarith)

/-! ## The placement is a rigid motion -/

/-- The length of a vector is unchanged by an orthogonal matrix. -/
lemma euclidNorm_mulVec {R : Matrix (Fin n) (Fin n) ℝ} (hR : Rᵀ * R = 1) (v : Fin n → ℝ) :
    euclidNorm (R.mulVec v) = euclidNorm v := by
  have hdot : R.mulVec v ⬝ᵥ R.mulVec v = v ⬝ᵥ v := by
    rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.mulVec_mulVec, hR,
      Matrix.one_mulVec]
  have hsq : euclidNorm (R.mulVec v) ^ 2 = euclidNorm v ^ 2 := by
    rw [euclidNorm_sq, euclidNorm_sq, hdot]
  nlinarith [euclidNorm_nonneg (R.mulVec v), euclidNorm_nonneg v, hsq]

/-- **Placement is rigid.**  Rotating a molecule and translating it onto a site
changes no distance inside the molecule, so the structure that is written has the
geometry that was read. -/
theorem euclidDist_orthogonal_add {R : Matrix (Fin n) (Fin n) ℝ} (hR : Rᵀ * R = 1)
    (t x y : Fin n → ℝ) :
    euclidDist (R.mulVec x + t) (R.mulVec y + t) = euclidDist x y := by
  have hdiff : (R.mulVec x + t) - (R.mulVec y + t) = R.mulVec (x - y) := by
    rw [Matrix.mulVec_sub]; abel
  rw [euclidDist, hdiff, euclidNorm_mulVec hR, euclidDist]

/-! ## The molecule and its own periodic images -/

lemma euclidDist_self_add (y t : Fin n → ℝ) : euclidDist y (y + t) = euclidNorm t := by
  have hsub : y - (y + t) = -t := by abel
  rw [euclidDist, hsub, euclidNorm_neg]

/-- **An image is at least `‖t‖ - D` away.**  Translating by `t` moves an atom
away from the base copy by at least the length of `t` less the size of the
molecule. -/
theorem sub_euclidDist_le_euclidDist_add (x y t : Fin n → ℝ) :
    euclidNorm t - euclidDist x y ≤ euclidDist x (y + t) := by
  have htri : euclidDist y (y + t) ≤ euclidDist y x + euclidDist x (y + t) :=
    euclidDist_triangle _ _ _
  rw [euclidDist_self_add, euclidDist_comm y x] at htri
  linarith

/-- **An image is at most `‖t‖ + D` away**, which is the upper bound that starts
the self-image search. -/
theorem euclidDist_add_le (x y t : Fin n → ℝ) :
    euclidDist x (y + t) ≤ euclidDist x y + euclidNorm t := by
  have htri : euclidDist x (y + t) ≤ euclidDist x y + euclidDist y (y + t) :=
    euclidDist_triangle _ _ _
  rwa [euclidDist_self_add] at htri

/-- **The self-image search may stop.**  A translation longer than `U + D` puts
every atom of the image further than `U` away, so once a candidate separation `U`
is in hand only the finitely many translations of length at most `U + D` remain
to be tested. -/
theorem lt_euclidDist_add_of_lt {x y t : Fin n → ℝ} {D U : ℝ}
    (hD : euclidDist x y ≤ D) (hlong : U + D < euclidNorm t) :
    U < euclidDist x (y + t) := by
  have hbound := sub_euclidDist_le_euclidDist_add x y t
  linarith

/-- **A small molecule cannot touch its own image.**  If every pair of atoms of
the molecule is within `D` of each other and every nonzero lattice translation is
at least `lam` long, then the molecule keeps `lam - D` from each of its periodic
copies -- the criterion `core/contacts.py` reports as the self-image
separation. -/
theorem molecule_image_separation {x y t : Fin n → ℝ} {D lam : ℝ}
    (hD : euclidDist x y ≤ D) (hlam : lam ≤ euclidNorm t) :
    lam - D ≤ euclidDist x (y + t) := by
  have hbound := sub_euclidDist_le_euclidDist_add x y t
  linarith

end Cellstine
