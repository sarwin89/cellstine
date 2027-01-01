import Mathlib
import RequestProject.GramCommensuration
import RequestProject.PrincipalStretches
import RequestProject.Rotation2D
import RequestProject.StrainSharing
import RequestProject.LagrangeGauss
import RequestProject.CoincidenceIndex
import RequestProject.MillerSlab
import RequestProject.StackingRegistry
import RequestProject.PeriodicGeometry
import RequestProject.FaceCircumradius
import RequestProject.TwistedBilayer
import RequestProject.NiggliCell
import RequestProject.LatticeGenerators
import RequestProject.VacuumGap
import RequestProject.ReciprocalMesh
import RequestProject.CoveringRadius
import RequestProject.CoveringBound
import RequestProject.SymmetricSupercell
import RequestProject.LayerHeights
import RequestProject.LayerPartition
import RequestProject.ContactDistance
import RequestProject.ViewFrame
import RequestProject.SurfaceAlignment
import RequestProject.DefectImageSeparation
import RequestProject.HermiteNormalForm
import RequestProject.SublatticeIntersection
import RequestProject.PairClassKey
import RequestProject.LatticeAutomorphisms
import RequestProject.SiteOrbits
import RequestProject.PairOrbits
import RequestProject.ConventionalCell
import RequestProject.MolecularBox
import RequestProject.PoscarScaling
import RequestProject.CriticalVoids
import RequestProject.StackingPeriod
import RequestProject.MeshShift
import RequestProject.MigrationPath
import RequestProject.BrillouinZone
import RequestProject.KPath
import RequestProject.MatchOrdering
import RequestProject.PlanarPointGroup
import RequestProject.PolarStack
import RequestProject.SiteTolerance
import RequestProject.MoleculeFraming
import RequestProject.CosetRepresentatives
import RequestProject.ViewProjection
import RequestProject.ParetoFront
import RequestProject.SurfacePlaneBasis
import RequestProject.PlaneSublattice
import RequestProject.CenteringLattice
import RequestProject.PlanarReduction
import RequestProject.PlaneGauge
import RequestProject.PruneBounds
import RequestProject.HexagonalTwist
import RequestProject.GaussStep
import RequestProject.VertexMerge
import RequestProject.PlaneImages
import RequestProject.MatchAngle
import RequestProject.LoneLattice
import RequestProject.MatchSelection
import RequestProject.MatchSearch

/-!
# Machine-checked mathematics behind the CELLSTINE moiré engine

This module gathers the formal results that back the native Gram-form search in
`moire/search/gram.py`, the shared periodic-geometry core in `core/geometry.py`,
and the quantities they report.  Every statement below is proved from Mathlib
with no additional axioms; `moire/MOIRE_SEARCH.md`, `moire/TWISTED_BILAYER.md`,
`core/GEOMETRY.md` and `core/KPATH.md` point here for the derivations.

| Reported quantity / search step | Formal statement |
| --- | --- |
| commensurate pair = equal Gram forms | `Cellstine.gram_eq_iff_exists_orthogonal` |
| Löwner join is a bound on the relative deformation | `Cellstine.loewner_sandwich_iff_deformation_sandwich` |
| principal stretches obey the budget | `Cellstine.abs_le_exp_of_deformation_bound` |
| the stretches are the roots of the Gram pencil | `Cellstine.det_pencil_sub_smul` |
| the discriminant the search evaluates is the pencil discriminant | `Cellstine.stretchDiscriminant_eq` |
| every edge of an accepted cell is a match of two lattice vectors | `Cellstine.edge_is_match` |
| the match angles of one cell differ by at most the spread | `Cellstine.norm_matchAngle_sub_twist_le`, `Cellstine.norm_matchAngle_cell_le` |
| so both edges fall in one group of the sorted, cut circle of angles | `Cellstine.exists_listed_near`, `Cellstine.gap_le_of_sub_le` |
| the integer test for a group with a single primitive cell is exact | `Cellstine.test_iff_exists_combination` |
| and the cell reported for such a group is the only one | `Cellstine.settled_group_complete` |
| a common divisor of an edge rules out a primitive cell | `Cellstine.isUnit_of_dvd_column` |
| the second edge is 60° to 120° from the first | `Cellstine.arg_mem_of_reduced` |
| discarding symmetry images and angles outside the window is safe | `Cellstine.Fold.norm_le_magnitude_add`, `Cellstine.Fold.magnitude_mem_window`, `Cellstine.accepted_rotate_iff` |
| an atom limit bounds the top cell and its edges | `Cellstine.top_cells_le`, `Cellstine.long_edge_sq_le` |
| a limited list has the smallest cells and the whole front | `Cellstine.Pareto.lt_of_few_before`, `Cellstine.Pareto.isRecord_iff_of_cap` |
| a proportional pair of Gram forms is exactly isotropic | `Cellstine.stretchDiscriminant_isotropic` |
| the principal stretches are always real | `Cellstine.stretchDiscriminant_nonneg` |
| the reported pair really are the principal stretches | `Cellstine.stretch_sq_add_sq`, `Cellstine.stretch_mul` |
| a budget `e` is the stretch window `[exp (-e), exp e]` | `Cellstine.abs_log_le_iff_mem_exp_interval` |
| the twist angle exists and is unique mod `2π` | `Cellstine.exists_twist_angle`, `Cellstine.twist_angle_unique` |
| the joint budget is the sum of the two budgets | `Cellstine.exists_strain_split_iff` |
| optimal strain sharing between the layers | `Cellstine.isLeast_shared_strain` |
| `--max-length` on a reduced basis bounds the lattice | `Cellstine.first_minimum`, `Cellstine.second_minimum` |
| a reduction round is a change of basis, and progress off the boundary | `Cellstine.gramValue_gaussStep`, `Cellstine.gaussStep_lt_of_not_reduced` |
| the `2\|B\| = A` boundary is reduced, and the exact rule cycles there | `Cellstine.isReducedGram_of_boundary`, `Cellstine.gaussStep_boundary_involutive` |
| accepting the boundary within a rounding width costs at most that width | `Cellstine.first_minimum_slack` |
| per-layer atom counts scale by `|det M|` | `Cellstine.card_quotient_range_eq_natAbs_det` |
| symmetry folding preserves the atom count | `Cellstine.coincidenceIndex_unimodular_invariant` |
| relabelling the shared cell leaves the class key alone | `Cellstine.classKey_mul_unimodular` |
| and equal keys mean exactly one relabelling apart | `Cellstine.exists_unimodular_of_classKey_eq` |
| turning both supercells round repeats a key, so half the symmetry pairs are redundant | `Cellstine.classKey_neg` |
| the running-minimum sweep is the Pareto front of (atom count, strain) | `Cellstine.Pareto.isRecord_iff_not_dominated` |
| a shortlisted candidate is undominated | `Cellstine.Pareto.eq_costs_of_isRecord_of_le` |
| the shortlist loses no trade-off | `Cellstine.Pareto.exists_isRecord_le`, `Cellstine.Pareto.exists_mem_le_of_isRecord_subset` |
| the front is a strict staircase | `Cellstine.Pareto.eq_of_isRecord_of_first_eq`, `Cellstine.Pareto.second_lt_of_isRecord_of_first_lt` |
| a Miller family needs coprime indices | `Cellstine.exists_dotProduct_eq_one_iff_gcd_eq_one` |
| the surface cell of a slab is primitive | `Cellstine.isUnit_det_of_plane_basis` |
| the in-plane pair the surface builder selects is a primitive cell | `Cellstine.abs_pairDet_eq_one_of_minimal` |
| the Euclid step spans the lattice points of the plane, so no in-plane vector is missed | `Cellstine.Plane.exists_kernel_coords`, `Cellstine.Plane.mem_span_iff_formValue_eq_zero` |
| and the pair it writes down is independent, of index one | `Cellstine.Plane.kernel_minors`, `Cellstine.Plane.exists_formSplit` |
| the reported surface cell angle lies in `(60°, 120°]` | `Cellstine.two_abs_gramInner_le_of_minima`, `Cellstine.shear_gram_of_hexagonal` |
| the reciprocal normal carries the Miller level | `Cellstine.reciprocal_dotProduct_eq_miller` |
| the translations of a cell form a group, of order dividing the atom count | `Cellstine.Centering.translationSubgroup`, `Cellstine.Centering.card_translations_dvd` |
| that order is a common denominator of the translations | `Cellstine.Centering.card_nsmul_mem_base` |
| a half-cell translation group is one of exactly six | `Cellstine.Centering.centering_classification` |
| the centring matrices span the lattice of their letter | `Cellstine.Centering.span_centeringA`, `Cellstine.Centering.span_centeringI`, `Cellstine.Centering.span_centeringF` |
| and halve or quarter the conventional cell accordingly | `Cellstine.Centering.det_centeringA`, `Cellstine.Centering.det_centeringF` |
| the in-plane translations of a layer form a group | `Cellstine.Planar.planarTranslations`, `Cellstine.Planar.mem_planarTranslations` |
| folding a layer onto its primitive in-plane cell loses no atom | `Cellstine.Centering.card_folded_mul_card_eq`, `Cellstine.Planar.card_planarTranslations_dvd` |
| the fold leaves the layer normal and every atomic height alone | `Cellstine.Planar.planarBasis_mul_row_two`, `Cellstine.Planar.vecMul_planarBasis_apply_two` |
| its index is the area ratio of the two in-plane rows | `Cellstine.Planar.det_planarBasis`, `Cellstine.Planar.planarBasis_isUnit` |
| negating the second reduced row restores a right-handed cell | `Cellstine.Planar.right_handed_of_reduced2` |
| reduction still leaves a choice of basis, and a hexagonal layer really has one | `Cellstine.Gauge.hexagonal_isGaugeChange` |
| two reduced bases of one plane lattice differ by entries in `{-1, 0, 1}` | `Cellstine.Gauge.abs_entries_le_one` |
| so the box the gauge fixing enumerates contains every reduced rewriting | `Cellstine.Gauge.abs_le_one_of_gramValue_le_first`, `Cellstine.Gauge.abs_le_one_of_gramValue_le_second` |
| and the candidate set, hence the folded cell, does not depend on the input basis | `Cellstine.Gauge.gaugeOrbit_eq_of_det_one`, `Cellstine.Gauge.selection_eq_of_det_one` |
| lattice planes are `1 / ‖g‖` apart | `Cellstine.isLeast_neighbouring_plane_distance` |
| a short Cartesian step is a short fractional step | `Cellstine.abs_coord_le_euclidNorm_mul_reciprocal` |
| the box of periodic images inside a cutoff is complete | `Cellstine.abs_shift_le_of_cartesian_le` |
| the shortest image lies in the box around the first guess | `Cellstine.abs_shift_le_of_le_guess` |
| the same bound in the plane of a slab, where the basis has no inverse | `Cellstine.Plane.abs_coeff_le_euclidNorm_mul_dual` |
| so the box of in-plane images inside a cutoff is complete too | `Cellstine.Plane.abs_shift_le_of_euclidNorm_le` |
| the pseudo-inverse the in-plane code uses is a legitimate right inverse | `Cellstine.Plane.exists_rightInverse`, `Cellstine.Plane.isUnit_gram_of_rightInverse` |
| rounding the fractional difference is *not* the shortest image | `Cellstine.rounding_is_not_the_minimum_image` |
| a rounded step shorter than half the shortest lattice vector needs no search | `Cellstine.euclidNorm_le_of_two_mul_le_shortest`, `Cellstine.euclidNorm_le_of_le_radius` |
| a rounded step far from every lattice point misses the match radius | `Cellstine.radius_lt_euclidNorm_sub_of_lt_shortest_sub` |
| a site match cannot hide outside the neighbouring buckets | `Cellstine.abs_fractional_bucket_diff_le_one` |
| a cell list of pitch `p` finds every pair within `p` | `Cellstine.abs_cartesian_bucket_diff_le_one` |
| a face of a tetrahedron needs no bigger circle than its sphere | `Cellstine.circumradius_le_of_cospherical` |
| a Niggli-reduced cell starts with a shortest lattice vector | `Cellstine.niggli_first_minimum`, `Cellstine.niggli_norm_sq_ge` |
| a lattice automorphism is a matrix that preserves the metric | `Cellstine.preservesGram_iff_orthogonal`, `Cellstine.preservesGram_iff_columns` |
| such a matrix is unimodular, and they form a group | `Cellstine.sq_det_eq_one_of_preservesGram`, `Cellstine.preservesGram_mul`, `Cellstine.preservesGram_inv` |
| the box the point-group search enumerates misses no vector | `Cellstine.abs_coord_le_sqrt_gram_inv_diag` |
| sweeping the generators finds the orbits of the whole group | `Cellstine.siteLinked_iff_mem_orbit` |
| the reported site label is the lowest index of its orbit | `Cellstine.orbitRep_eq_iff_siteLinked`, `Cellstine.orbitRep_le` |
| the same sweep on *pairs* finds the divacancy classes of the whole group | `Cellstine.pairLinked_iff_exists_symmetry`, `Cellstine.pairPermHom` |
| pairs outside the cutoff never have to be visited | `Cellstine.siteLinkedOn_iff_siteLinked` |
| the single-integer pair address is injective, so the search finds the image | `Cellstine.pairCode_injOn` |
| searching in the reduced basis and conjugating back changes no answer | `Cellstine.gram_mul`, `Cellstine.preservesGram_conj` |
| the point group, hence the crystal family, is the same in every basis | `Cellstine.pointGroupEquiv`, `Cellstine.card_preservesGram_eq` |
| the multiplicity is the number of lattice points per conventional cell | `Cellstine.card_cosets_mul_abs_det` |
| the centring vectors are exact twelfths, so the integer key is lossless | `Cellstine.det_smul_conventionalCoords`, `Cellstine.twelve_mul_coords_isInt` |
| the shortest vector along a symmetry axis generates that axis | `Cellstine.exists_primitive_axis_generator` |
| a molecule read from an XYZ lands strictly inside its padded box | `Cellstine.bboxShift_mem_cell` |
| the requested vacuum is the minimum image separation of that molecule | `Cellstine.bbox_image_separation` |
| a negative POSCAR scaling factor delivers exactly that volume | `Cellstine.abs_det_volumeScale_smul` |
| and keeps the handedness a plain multiplier would flip | `Cellstine.det_volumeScale_smul_pos_iff`, `Cellstine.det_smul_neg_of_neg` |
| a scaling factor leaves fractional coordinates alone | `Cellstine.vecMul_scaled_cell` |
| wrapping into the cell moves an atom by a whole lattice vector | `Cellstine.wrap_mem_Ico`, `Cellstine.wrap_sub_mem_lattice` |
| eliminating one generator against another keeps the lattice | `Cellstine.span_insert_add_smul` |
| a basis cannot always be selected from a generating set | `Cellstine.span_generators_eq_top`, `Cellstine.one_zero_not_mem_span_pair` |
| `A-A`, `B-B` and `C-C` are one interface contact | `Cellstine.contact_classes_card` |
| reversing a stacking order negates every layer step | `Cellstine.mirrorWord_wordOf` |
| turning an interface over reverses and negates its word | `Cellstine.flipWord_wordOf` |
| two chiral slabs give six distinct interfaces | `Cellstine.mirror_classes_card` |
| two interchangeable slabs give five | `Cellstine.full_classes_card` |
| two monolayers give two distinct contacts | `Cellstine.monolayer_classes_card` |
| the commensurate twist angle of an index pair | `Cellstine.cos_twistAngle` |
| a moiré cell holds `m² + mn + n²` primitive cells | `Cellstine.card_moire_cell` |
| the three-fold rotation acts as a cube root of unity | `Cellstine.rotationRoot_sq_add_self_add_one` |
| one atomic plane has `(N + 2) / 3` inequivalent sites | `Cellstine.card_rotationOrbits` |
| the layer sweep is the single-linkage partition | `Cellstine.linked_iff_smallGaps` |
| the printed plane number names the component | `Cellstine.layerIndex_eq_iff_linked` |
| the atom pairing of a migration path is the cheapest one | `Cellstine.assignment_cost_le_of_dual_certificate`, `Cellstine.assignment_cost_le_of_labelled_certificate` |
| taking each atom's shortest image minimises the whole path | `Cellstine.sum_norm_sq_min_le` |
| the images of a path are evenly spaced and add up to its length | `Cellstine.pathImage_step_norm`, `Cellstine.pathImage_total_length` |
| no chain of images between two structures is shorter | `Cellstine.norm_sub_le_chain_length` |
| plane 1 is the bottom of the structure | `Cellstine.layerIndex_mono` |
| the origin and the sense of the direction change no layer | `Cellstine.linked_add_const`, `Cellstine.linked_neg` |
| looking the other way reverses the plane numbering | `Cellstine.layerIndex_reverse_add` |
| the planes of `(h k l)` are `gcd (h, k, l) / ‖g‖` apart | `Cellstine.exists_int_combination_iff_gcd_dvd` |
| the vacuum gap is measured along the surface normal | `Cellstine.cellHeight_mul_area_eq_abs_det` |
| moving the slab in the cell does not change the gap | `Cellstine.vacuumGap_translate` |
| refitting the cell gives exactly the requested gap | `Cellstine.vacuumGap_fitCell`, `Cellstine.le_vacuumGap_fitCell` |
| refitting never compresses a structure | `Cellstine.fitScale_one_le`, `Cellstine.vacuumGap_le_fitCell` |
| the planar search tests exactly metric preservation | `Cellstine.gram_preserving_iff_columns` |
| its enumeration box misses no candidate column | `Cellstine.planarForm_box_bound` |
| a metric-preserving operation is unimodular | `Cellstine.det_sq_eq_one_of_gram_preserving` |
| no five-fold planar axis | `Cellstine.planar_trace_sq_le_four`, `Cellstine.int_trace_mem_of_sq_le_four` |
| the idealised cell is exactly symmetric | `Cellstine.averageMetric_invariant` |
| an already ideal cell is returned unchanged | `Cellstine.averageMetric_eq_self` |
| the idealised metric is still positive definite | `Cellstine.averageMetric_pos` |
| idealising moves no entry further than the group does | `Cellstine.averageMetric_sub_apply_le` |
| the match ranking never prefers a more strained match | `Cellstine.lt_of_quantise_lt`, `Cellstine.strain_lt_or_tie` |
| its strain ties really are ties, to the declared resolution | `Cellstine.abs_sub_le_of_quantise_eq`, `Cellstine.quantise_lt_of_add_lt` |
| the published twisted-MoS2 rows | `Cellstine.mos2_reference_table`, `Cellstine.mos2_reference_sites` |
| the reciprocal basis is dual to the cell | `Cellstine.mul_reciprocalBasis_transpose`, `Cellstine.reciprocalBasis_reciprocalBasis` |
| a supercell has the reciprocal basis `M⁻ᵀ B` | `Cellstine.reciprocalBasis_supercell` |
| a supercell wavevector set contains the cell's | `Cellstine.reciprocal_mem_supercell_lattice` |
| `|det M|` wavevectors fold onto one, and a mesh has `n₁n₂n₃` points | `Cellstine.fold_index_eq_natAbs_det`, `Cellstine.mesh_card_eq_prod` |
| a symmetry acts on a wavevector by `k ↦ k W⁻¹` | `Cellstine.dotProduct_vecMul_inv_mulVec` |
| the mesh carries the rotations and time reversal | `Cellstine.meshSet_vecMul_mem`, `Cellstine.meshSet_neg_mem`, `Cellstine.meshSet_vecMul_bijective` |
| the reported weights are orbit sizes that add up | `Cellstine.sum_orbit_card_eq_card` |
| `⌈L / s⌉` divisions meet the spacing, and no fewer do | `Cellstine.mesh_spacing_le`, `Cellstine.lt_mesh_spacing_of_pred` |
| neighbouring mesh points are `‖b‖ / n` apart | `Cellstine.dist_meshPoint_succ` |
| a whole grid step on the `KPOINTS` shift line is no shift at all | `Cellstine.axisMesh_add_two`, `Cellstine.axisMeshPoint_whole_step` |
| so `Monkhorst` plus a half step is the Γ-centred mesh | `Cellstine.axisMesh_two` |
| and that is a different mesh, one that does contain Γ | `Cellstine.axisMesh_one_ne_axisMesh_zero`, `Cellstine.zero_notMem_axisMesh_one` |
| `--symmetric` misses no rotation-invariant supercell | `Cellstine.square_invariant_iff_exists_generator`, `Cellstine.hex_invariant_iff_exists_generator` |
| such a supercell holds `Q v` primitive cells | `Cellstine.index_square`, `Cellstine.index_hex` |
| joining two of them can only strain isotropically | `Cellstine.similarity_of_generators`, `Cellstine.norm_similarity` |
| the atoms on an empty sphere are within a diameter of each other | `Cellstine.dist_le_two_mul_of_dist_eq` |
| sampling plus the step bounds the largest empty sphere | `Cellstine.infDist_le_of_sampled`, `Cellstine.exists_grid_node_dist_le` |
| a box is bounded by its centre plus its reach | `Cellstine.le_of_mem_box`, `Cellstine.infDist_le_of_mem_box` |
| the reach of a box is attained at a corner | `Cellstine.exists_corner_bound`, `Cellstine.norm_le_corner_sup` |
| refining a box loses none of it, and pruning loses no maximum | `Cellstine.mem_subdivision`, `Cellstine.branch_and_bound_sound` |
| a layer height is measured along the outward normal | `Cellstine.layerHeight_fractional` |
| re-choosing the in-plane basis moves no atom | `Cellstine.orientedNormal_basis_change`, `Cellstine.layerHeight_basis_change` |
| swapping the in-plane vectors does not turn the slab over | `Cellstine.orientedNormal_swap` |
| heights order the atoms from the bottom of the cell up | `Cellstine.layerHeight_lt_layerHeight` |
| a placement reaches exactly the requested height | `Cellstine.placedHeights_inf'` |
| the requested height is a guaranteed clearance | `Cellstine.height_le_euclidDist`, `Cellstine.height_le_contactDistance` |
| an off-site atom is further away than its height | `Cellstine.euclidDist_offset_eq_sqrt`, `Cellstine.lt_euclidDist_offset` |
| placing a molecule does not deform it | `Cellstine.euclidDist_orthogonal_add` |
| the self-image search may stop at `U + D` | `Cellstine.lt_euclidDist_add_of_lt` |
| a molecule of diameter `D` keeps `λ₁ − D` from its images | `Cellstine.molecule_image_separation` |
| the molecule/substrate cut is exactly the gap it is placed in | `Cellstine.height_lt_gapCut`, `Cellstine.gapCut_lt_height` |
| every atom is half a gap clear of the cut, and no cut does better | `Cellstine.gapCut_clearance_below`, `Cellstine.gapCut_clearance_above`, `Cellstine.exists_height_near_of_mem_range` |
| unwrapping a molecule moves each atom by a whole lattice vector | `Cellstine.unwrapTo_sub_mem`, `Cellstine.unwrapTo_mem_Ico` |
| the largest empty arc is the branch cut of smallest span | `Cellstine.arcSpan_eq_one_sub_emptyArc`, `Cellstine.exists_start_mem_arcSpan_eq`, `Cellstine.arcSpan_min_le` |
| the recentred molecule lies strictly inside the cell | `Cellstine.arcSpan_lt_one`, `Cellstine.centred_mem_Ioo` |
| the in-plane repeats leave `2 · padding` of empty cell | `Cellstine.inplaneRepeats_clearance`, `Cellstine.inplaneRepeats_le` |
| a tolerance below half the site separation merges nothing | `Cellstine.unique_site_of_two_mul_lt`, `Cellstine.eq_of_dist_le_tolerance` |
| a matched operation permutes the sites | `Cellstine.site_match_injOn`, `Cellstine.site_match_image_eq` |
| and that bound is sharp, and matching is not transitive | `Cellstine.tolerance_merge_sharp`, `Cellstine.within_tolerance_not_transitive` |
| an alternating cut is stoichiometric or symmetric, never both | `Cellstine.stoichiometric_iff_even`, `Cellstine.terminations_eq_iff_odd`, `Cellstine.not_stoichiometric_and_symmetric` |
| the frame a structure is drawn in is right-handed and orthonormal | `Cellstine.viewFrame_mul_transpose`, `Cellstine.viewFrame_det_eq_one` |
| a panel never exaggerates a separation, and shows it exactly at one depth | `Cellstine.planarProj_dist_sq_add`, `Cellstine.planarProj_dist_le`, `Cellstine.planarProj_dist_eq_iff` |
| one atom hides another exactly along the direction of observation | `Cellstine.planarProj_eq_iff_smul` |
| so the further species is drawn first and covers nothing | `Cellstine.depth_lt_of_separated`, `Cellstine.drawn_later_of_separated` |
| aligning a slab is a rotation, so no distance changes | `Cellstine.alignFrame_det_eq_one`, `Cellstine.alignFrame_preserves_dist_sq` |
| `a` lands exactly on the `x` axis and `b` exactly in the plane | `Cellstine.alignFrame_apply_first`, `Cellstine.alignFrame_apply_second_height` |
| `b` lands on the `+y` side, at the width of the surface cell | `Cellstine.alignFrame_apply_second_pos` |
| the new `z` is the height above the surface plane | `Cellstine.alignFrame_height`, `Cellstine.alignFrame_height_pos` |
| the defect-image distances are the lattice vector lengths | `Cellstine.imageDistances_eq_latticeNorms` |
| the separation depends on the lattice, not on the basis chosen | `Cellstine.latticeVectors_vecMul_unimodular`, `Cellstine.imageSeparation_basis_change` |
| a supercell never brings the images closer | `Cellstine.imageSeparation_sublattice_le` |
| a cell of volume `V` cannot beat `(6V/π)^(1/3)` | `Cellstine.exists_lattice_vector_norm_le_minkowski` |
| a slab cell of area `A` cannot beat `2√(A/π)` in plane | `Cellstine.exists_plane_lattice_vector_norm_le_minkowski` |
| the Hermite enumeration lists no supercell twice | `Cellstine.hermite_unique` |
| the Hermite enumeration misses no supercell | `Cellstine.exists_hermite_rowLattice_eq`, `Cellstine.exists_hermite_rowLattice_eq_plane` |
| a Hermite supercell holds the product of its diagonal | `Cellstine.hermite_det`, `Cellstine.hermite_index` |
| the `gcd` and Bezout triple spans the column lattice it came from | `Cellstine.latticeOf_columnHnf` |
| the box of translations is a transversal: one image per coset | `Cellstine.existsUnique_mem_hnfBox` |
| so every atom is copied exactly `\|det M\|` times | `Cellstine.card_hnfBox`, `Cellstine.hnf_card_eq_abs_det` |
| a stack cell sits inside a layer cell exactly when it factors over `ℤ` | `Cellstine.rowLattice_le_iff_exists_factor`, `Cellstine.factor_unique` |
| the kernel of the stacked matrix returns the intersection of the layer cells | `Cellstine.rowLattice_eq_inf_of_kernel_spanning` |
| that intersection is the largest cell common to the layers | `Cellstine.isGreatest_inf_rowLattice` |
| it is a genuine cell, and the smallest common one | `Cellstine.det_ne_zero_of_rowLattice_eq_inf`, `Cellstine.isLeast_abs_det_inf` |
| and no bigger than the two layer cells together | `Cellstine.card_quotient_inf_le` |
| so the rebuilt layers all carry one and the same cell | `Cellstine.stack_shares_cell` |
| the atom count of a partial stack is a lower bound for every stack extending it | `Cellstine.prefixAtoms_le_stackAtoms` |
| so the combination walk may drop a prefix already over the atom budget | `Cellstine.prune_atoms_sound` |
| a sublattice cell is at least as long as the cell it sits in | `Cellstine.second_gram_le_of_sublattice`, `Cellstine.second_norm_sq_le_of_sublattice` |
| so the walk may drop a prefix whose cell is already too long | `Cellstine.prune_length_sound` |
| the commensurate twists of a hexagonal bilayer have cosine `(4mn - m² - n²) / (2(m² - mn + n²))` | `Cellstine.HexTwist.twistCos_eq`, `Cellstine.HexTwist.dotProduct_latVec` |
| each is a rotation, rational in the lattice basis with denominator `Q = m² - mn + n²` | `Cellstine.HexTwist.twistMatrix_gram`, `Cellstine.HexTwist.twistMatrix_det`, `Cellstine.HexTwist.twistMatrix_mulVec` |
| and its coincidence cell holds `Q` primitive cells, so it is `a √Q` long | `Cellstine.HexTwist.coincidence_mulVec`, `Cellstine.HexTwist.coincidence_det`, `Cellstine.HexTwist.coincidence_length` |
| an empty sphere can grow exactly when the contacts leave a gap | `Cellstine.exists_escape_iff_origin_notMem_convexHull`, `Cellstine.exists_pos_infDist_lt` |
| a centre the contacts span is a critical point of the distance | `Cellstine.dist_sq_le_of_origin_mem_convexHull` |
| a centre the contacts surround is a strict local maximum | `Cellstine.infDist_lt_of_origin_mem_interior` |
| the bcc octahedral site is a saddle of radius `a / 2` | `Cellstine.bcc_infDist_octahedral`, `Cellstine.bcc_octahedral_contacts`, `Cellstine.bcc_infDist_lt_octahedral_shift` |
| its contacts are antipodal, so it is still a critical point | `Cellstine.bcc_octahedral_origin_mem_convexHull` |
| the bcc tetrahedral hole is the wider one, `a √5 / 4` | `Cellstine.bcc_infDist_tetrahedral`, `Cellstine.bcc_octahedral_lt_tetrahedral` |
| a stack closes up after `L` layers exactly when its period divides `L` | `Cellstine.isStackPeriod_iff_dvd` |
| `ABCABC` has period three, so four layers are a fault | `Cellstine.fcc111_isStackPeriod_iff`, `Cellstine.fcc111_not_isStackPeriod_four` |
| a vacuum-free cell of whole periods holds the bulk density | `Cellstine.stack_height`, `Cellstine.stack_count`, `Cellstine.stack_density` |
| stopping at the last layer instead of its repeat overstates the density | `Cellstine.density_span_lt_density_repeat` |
| the zone is the bisector half spaces the search intersects | `Cellstine.wignerSeitz_eq_halfSpaces`, `Cellstine.convex_wignerSeitz` |
| a bisector whose midpoint is cut off carries no face | `Cellstine.inner_le_normSq_of_mem_bisector`, `Cellstine.norm_half_le_of_mem_bisector` |
| the reported inradius is a guaranteed clearance | `Cellstine.mem_wignerSeitz_of_norm_lt_half` |
| the zone tiles, so every wavevector has one copy in it | `Cellstine.sub_mem_wignerSeitz_of_min`, `Cellstine.norm_eq_of_both_mem` |
| a ray leaves the zone exactly once | `Cellstine.boundaryScale_smul_mem`, `Cellstine.notMem_of_boundaryScale_lt` |
| the zone has volume `(2π)³ / |det A|` | `Cellstine.det_reciprocalBasis` |
| a corner found once per plane triple is merged exactly once | `Cellstine.Merge.linked_iff_true_eq` |
| merging a corner does not move it | `Cellstine.Merge.dist_centroid_le` |
| an isolated `k`-point has denominator dividing its little co-group | `Cellstine.card_smul_isIntegerVector` |
| so the grid of denominator 48 misses none of them | `Cellstine.isIntegerVector_nsmul_of_dvd` |
| the little co-group survives a zone copy and time reversal | `Cellstine.fixesModLattice_add_int`, `Cellstine.fixesModLattice_neg` |
| a symmetry line is the stratum moved along its fixed direction | `Cellstine.fixesModLattice_add_fixed` |
| the band-plot abscissa is the distance walked | `Cellstine.dist_pathPoint_succ`, `Cellstine.sum_dist_pathPoint` |
-/

open scoped BigOperators
open scoped Real
open scoped Nat
open scoped Classical
open scoped Pointwise

set_option maxHeartbeats 8000000
set_option maxRecDepth 4000
set_option synthInstance.maxHeartbeats 20000
set_option synthInstance.maxSize 128

set_option relaxedAutoImplicit false
set_option autoImplicit false

set_option pp.fullNames true
set_option pp.structureInstances true
set_option pp.coercions.types true
set_option pp.funBinderTypes true
set_option pp.letVarTypes true
set_option pp.piBinderTypes true

set_option grind.warning false
