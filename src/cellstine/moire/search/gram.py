"""Native vectorised Gram-form search for commensurate bilayer supercells.

The engine matches single lattice vectors of the two layers by length, groups the
matches by the rotation they imply, and combines them into supercells whose metric
(Gram) forms satisfy the Loewner inequalities implied by the strain budgets; see
:mod:`cellstine.moire.search.gram_matches`.  The twist angle is never scanned.

``top_strain`` and ``bottom_strain`` are absolute bounds on principal logarithmic
(Hencky) strain.  A budget ``e`` therefore permits principal stretches in
``[exp(-e), exp(e)]``; it is not an engineering-strain percentage.

The finishing stage turns raw solutions into *reportable* ones:

* pairs whose coincidence lattice is finer than the reported supercell (that is,
  plain supercells of a smaller commensurate cell) are dropped,
* pairs related by ``(M, N) -> (G_t M K, G_b N K)`` for layer symmetries ``G_t``,
  ``G_b`` and a common unimodular ``K`` describe the very same bilayer, so only
  one representative of each such orbit is reported,
* the twist angle is folded into the fundamental range implied by the two layer
  symmetries, with the integer matrices moved along so that they still generate
  exactly the reported angle,
* the shared moire cell is Lagrange reduced, made right handed, and rotated so
  its first vector lies along ``+x``,
* both the relative and the per-layer realised principal strains are reported.
"""

from __future__ import annotations

import math
import time
from dataclasses import fields, replace

import numpy as np

from ...core.symmetry2d import cartesian_rotation_angles
from .gram_config import (
    SearchConfig,
    SearchResult,
    SymmetricBranchUnavailable,
    _REL,
)
from .gram_lattice import (
    _expand,
    _first_per_key,
    _gauge_group,
    _gram_of_basis,
    _gram_triples,
    _internal_length_scale,
    _lattice_vectors,
    _point_group,
    _proper_subgroup,
    _reduce_basis,
    _vector_orbit_representatives,
)
from .gram_matches import _ANGLE_PAD, match_angle_spread, matched_pairs
from .gram_pairs import (
    _canonical_pair_keys,
    _primitive_pair_keys,
    _shape_mask,
    _twist_angles,
)
from .gram_report import (
    _finalize,
    _folded_twist_magnitude,
    coincidence_index,
    has_untwisted_mirror,
    ranking_strain,
)

__all__ = [
    "SearchConfig",
    "SearchResult",
    "SymmetricBranchUnavailable",
    "coincidence_index",
    "search",
    "search_smallest",
    "symmetric_branch_applies",
]

def _common_basis_keys(
    top_matrices: np.ndarray, bottom_matrices: np.ndarray, indices: np.ndarray | None = None
) -> np.ndarray:
    """Exact keys modulo the common relabelling ``(M, N) -> (M K, N K)``.

    The coincidence index is unchanged by ``K``, so primitive and imprimitive
    pairs never share a class and each gets its cheapest exact key: the
    gcd-free :func:`_primitive_pair_keys` for the first, the column-HNF
    :func:`_canonical_pair_keys` for the rest.  A leading column keeps the two
    kinds of key apart.  ``indices`` may pass coincidence indices already known.
    """

    if indices is None:
        indices = coincidence_index(top_matrices, bottom_matrices)
    primitive = indices == 1
    if np.all(primitive):
        return _primitive_pair_keys(top_matrices, bottom_matrices)
    keys = np.zeros((len(top_matrices), 9), dtype=np.int64)
    keys[primitive, 1:6] = _primitive_pair_keys(
        top_matrices[primitive], bottom_matrices[primitive]
    )
    keys[~primitive, 0] = 1
    keys[~primitive, 1:] = _canonical_pair_keys(
        top_matrices[~primitive], bottom_matrices[~primitive]
    )
    return keys


def _angle_representatives(config: SearchConfig, spread: float):
    """Mask of match angles that keeps one representative of every twist.

    The reported twist is the smallest in magnitude among the images under the layer
    symmetries.  A match of an acceptable pair lies within half a spread of its twist, and
    the folded magnitude changes no faster than the angle, so cutting with that much slack
    keeps every match of the representative.
    """

    slack = spread + _ANGLE_PAD
    window = config.twist_window_radians
    mirrored = config.fold_symmetry and has_untwisted_mirror(config)

    def mask(angle: np.ndarray) -> np.ndarray:
        keep = np.ones(len(angle), dtype=bool)
        if not config.fold_symmetry and window is None:
            return keep
        magnitude = _folded_twist_magnitude(config, angle)
        if window is not None:
            keep &= (magnitude >= window[0] - slack) & (magnitude <= window[1] + slack)
        if config.fold_symmetry:
            keep &= np.abs(angle) <= magnitude + 2.0 * slack
            if mirrored:
                keep &= angle >= -slack
        return keep

    return mask


def _common_rotations(config: SearchConfig, top_gauge: np.ndarray) -> np.ndarray:
    """Top-layer rotations whose angle is also a symmetry of the bottom layer."""

    identity = np.eye(2, dtype=np.int64)[None, :, :]
    if not config.fold_symmetry:
        return identity
    group = _proper_subgroup(np.asarray(config.top_group, dtype=np.int64))
    order = math.gcd(
        len(group), len(_proper_subgroup(np.asarray(config.bottom_group, dtype=np.int64)))
    )
    turns = cartesian_rotation_angles(config.top_basis, group) * order / (2.0 * math.pi)
    shared = np.abs(turns - np.round(turns)) < 1e-4
    return _gauge_group(group[shared], top_gauge)


def _general_search(config: SearchConfig) -> SearchResult:
    clock = time.perf_counter
    started = clock()
    lower, upper = config._band
    length_scale = _internal_length_scale(config)
    top_basis, top_gauge = _reduce_basis(config.top_basis / length_scale)
    bottom_basis, bottom_gauge = _reduce_basis(config.bottom_basis / length_scale)
    top_area, bottom_area = np.linalg.det(top_basis), np.linalg.det(bottom_basis)
    max_squared = (config.max_length / length_scale) ** 2
    max_area = math.inf
    if config.max_atoms is not None:
        # A reduced cell of bounded area and aspect ratio has a bounded long side.
        cells = config.max_atoms / (
            config.top_atoms + config.bottom_atoms * lower * top_area / bottom_area
        )
        max_area = cells * top_area * (1.0 + 1e-9)
        longest = max_area * config.max_aspect_ratio * 2.0 / math.sqrt(3.0)
        max_squared = min(max_squared, longest * (1.0 + 1e-6))
    top, bottom, top_gram, bottom_gram, counts = matched_pairs(
        config,
        top_basis,
        bottom_basis,
        max_squared,
        _angle_representatives(config, match_angle_spread(lower, upper)),
        _common_rotations(config, top_gauge),
        max_area,
    )
    after_pairs = clock()

    top_multiplicity = top[:, 0, 0] * top[:, 1, 1] - top[:, 0, 1] * top[:, 1, 0]
    bottom_multiplicity = (
        bottom[:, 0, 0] * bottom[:, 1, 1] - bottom[:, 0, 1] * bottom[:, 1, 0]
    )
    keep = _shape_mask(top_gram[:, 0], top_gram[:, 1], top_gram[:, 2], config)
    if config.min_length is not None:
        keep &= top_gram[:, 0] >= (config.min_length / length_scale) ** 2 * (1.0 - _REL)
    if config.max_atoms is not None:
        keep &= (
            top_multiplicity * config.top_atoms + bottom_multiplicity * config.bottom_atoms
            <= config.max_atoms
        )
    indices = coincidence_index(top, bottom)
    imprimitive = 0
    if config.primitive_only:
        imprimitive = int(np.count_nonzero(indices != 1))
        keep &= indices == 1
    rows = np.flatnonzero(keep)
    if not (config.fold_symmetry and config.primitive_only):
        # Otherwise the symmetry folding of the report removes these repeats as well.
        rows = rows[_first_per_key(_common_basis_keys(top[rows], bottom[rows], indices[rows]))]
    top, bottom = top[rows], bottom[rows]
    twist = _twist_angles(
        top_basis, bottom_basis, top[:, :, 0], top[:, :, 1], bottom[:, :, 0], bottom[:, :, 1]
    )
    stats = {
        "branch": "general",
        **counts,
        "n_imprimitive_rows_join": imprimitive,
        "t_join": after_pairs - started,
        "t_finish": clock() - after_pairs,
        "t_total": clock() - started,
    }
    return _finalize(
        config,
        top_gauge @ top,
        bottom_gauge @ bottom,
        top_gram[rows],
        bottom_gram[rows],
        top_multiplicity[rows],
        bottom_multiplicity[rows],
        twist,
        stats,
        length_scale,
        coincidence=indices[rows],
    )


def _right_handed_rotation(rotation: np.ndarray) -> np.ndarray:
    if rotation[1, 0] >= 0:
        return rotation.astype(np.int64)
    trace = rotation[0, 0] + rotation[1, 1]
    return np.array(
        [
            [trace - rotation[0, 0], -rotation[0, 1]],
            [-rotation[1, 0], trace - rotation[1, 1]],
        ],
        dtype=np.int64,
    )


def _rotation_generator(metric: np.ndarray, tolerance: float = 1e-10):
    group = _proper_subgroup(_point_group(metric, tolerance=tolerance))
    traces = group[:, 0, 0] + group[:, 1, 1]
    square = np.nonzero(traces == 0)[0]
    if square.size:
        return _right_handed_rotation(group[square[0]]), 0
    if np.any((traces == 1) | (traces == -1)):
        hexagonal = np.nonzero(traces == 1)[0]
        if hexagonal.size:
            return _right_handed_rotation(group[hexagonal[0]]), -1
    return None, None


def symmetric_branch_applies(config: SearchConfig) -> bool:
    """Return whether both layers have the same square or hexagonal rotation family."""
    length_scale = _internal_length_scale(config)
    top_basis, _ = _reduce_basis(config.top_basis / length_scale)
    bottom_basis, _ = _reduce_basis(config.bottom_basis / length_scale)
    top_rotation, top_kind = _rotation_generator(_gram_of_basis(top_basis))
    bottom_rotation, bottom_kind = _rotation_generator(_gram_of_basis(bottom_basis))
    return (
        top_rotation is not None
        and bottom_rotation is not None
        and top_kind == bottom_kind
    )


def _invariant_table(
    metric: np.ndarray,
    rotation: np.ndarray,
    radius_squared: float,
    fold: bool,
    group: np.ndarray | None = None,
):
    vectors, squared = _lattice_vectors(metric, radius_squared)
    if fold and len(vectors):
        folding_group = (
            _proper_subgroup(_point_group(metric, tolerance=1e-10))
            if group is None
            else _proper_subgroup(group)
        )
        keep = _vector_orbit_representatives(vectors, folding_group)
        vectors, squared = vectors[keep], squared[keep]
    rotated = vectors @ rotation.T
    index = np.abs(
        vectors[:, 0] * rotated[:, 1] - vectors[:, 1] * rotated[:, 0]
    )
    return vectors, rotated, squared, index


def _symmetric_search(config: SearchConfig) -> SearchResult:
    clock = time.perf_counter
    started = clock()
    lower, upper = config._band
    length_scale = _internal_length_scale(config)
    top_basis, top_gauge = _reduce_basis(config.top_basis / length_scale)
    bottom_basis, bottom_gauge = _reduce_basis(config.bottom_basis / length_scale)
    top_metric, bottom_metric = _gram_of_basis(top_basis), _gram_of_basis(bottom_basis)
    top_rotation, top_kind = _rotation_generator(top_metric)
    bottom_rotation, bottom_kind = _rotation_generator(bottom_metric)
    if top_rotation is None or bottom_rotation is None or top_kind != bottom_kind:
        raise SymmetricBranchUnavailable(
            "the symmetric branch requires both layers to be square or hexagonal "
            "with the same rotation order"
        )
    max_length = config.max_length / length_scale
    min_length = None if config.min_length is None else config.min_length / length_scale
    max_squared = max_length * max_length
    top_first, top_second, top_squared, top_index = _invariant_table(
        top_metric,
        top_rotation,
        max_squared,
        config.fold_symmetry,
        _gauge_group(config.top_group, top_gauge),
    )
    if min_length is not None:
        keep = top_squared >= min_length**2 * (1.0 - _REL)
        top_first, top_second = top_first[keep], top_second[keep]
        top_squared, top_index = top_squared[keep], top_index[keep]
    bottom_first, bottom_second, bottom_squared, bottom_index = _invariant_table(
        bottom_metric,
        bottom_rotation,
        upper * max_squared,
        config.fold_symmetry,
        _gauge_group(config.bottom_group, bottom_gauge),
    )
    after_tables = clock()
    low = np.searchsorted(
        bottom_squared, lower * top_squared * (1.0 - _REL), side="left"
    )
    high = np.searchsorted(
        bottom_squared, upper * top_squared * (1.0 + _REL), side="right"
    )
    top_rows, bottom_rows = _expand(low, high, np.arange(len(top_squared)))
    p, q = top_squared[top_rows], bottom_squared[bottom_rows]
    exact = (q >= lower * p) & (q <= upper * p)
    top_rows, bottom_rows = top_rows[exact], bottom_rows[exact]
    if config.max_atoms is not None:
        atom_keep = (
            top_index[top_rows] * config.top_atoms
            + bottom_index[bottom_rows] * config.bottom_atoms
            <= config.max_atoms
        )
        top_rows, bottom_rows = top_rows[atom_keep], bottom_rows[atom_keep]
    after_join = clock()
    top_first_result, top_second_result = top_first[top_rows], top_second[top_rows]
    bottom_first_result, bottom_second_result = (
        bottom_first[bottom_rows],
        bottom_second[bottom_rows],
    )
    p11, p12, p22 = _gram_triples(
        top_metric, top_first_result, top_second_result
    )
    q11, q12, q22 = _gram_triples(
        bottom_metric, bottom_first_result, bottom_second_result
    )
    shape_keep = _shape_mask(p11, p12, p22, config)
    top_first_result, top_second_result = (
        top_first_result[shape_keep],
        top_second_result[shape_keep],
    )
    bottom_first_result, bottom_second_result = (
        bottom_first_result[shape_keep],
        bottom_second_result[shape_keep],
    )
    p11, p12, p22 = p11[shape_keep], p12[shape_keep], p22[shape_keep]
    q11, q12, q22 = q11[shape_keep], q12[shape_keep], q22[shape_keep]
    top_multiplicity = top_index[top_rows][shape_keep]
    bottom_multiplicity = bottom_index[bottom_rows][shape_keep]
    top_cartesian = top_first_result @ top_basis.T
    bottom_cartesian = bottom_first_result @ bottom_basis.T
    twist = np.arctan2(
        top_cartesian[:, 0] * bottom_cartesian[:, 1]
        - top_cartesian[:, 1] * bottom_cartesian[:, 0],
        top_cartesian[:, 0] * bottom_cartesian[:, 0]
        + top_cartesian[:, 1] * bottom_cartesian[:, 1],
    )
    top_reduced = np.stack([top_first_result, top_second_result], axis=2)
    bottom_reduced = np.stack([bottom_first_result, bottom_second_result], axis=2)
    unique = _first_per_key(_common_basis_keys(top_reduced, bottom_reduced))
    top_reduced, bottom_reduced = top_reduced[unique], bottom_reduced[unique]
    p11, p12, p22 = p11[unique], p12[unique], p22[unique]
    q11, q12, q22 = q11[unique], q12[unique], q22[unique]
    top_multiplicity, bottom_multiplicity = (
        top_multiplicity[unique],
        bottom_multiplicity[unique],
    )
    twist = twist[unique]
    top_matrices = top_gauge @ top_reduced
    bottom_matrices = bottom_gauge @ bottom_reduced
    stats = {
        "branch": "symmetric",
        "symmetry_kind": "hexagonal" if top_kind == -1 else "square",
        "n_top_rows": int(len(top_squared)),
        "n_bottom_rows": int(len(bottom_squared)),
        "t_tables": after_tables - started,
        "t_join": after_join - after_tables,
        "t_finish": clock() - after_join,
        "t_total": clock() - started,
    }
    return _finalize(
        config,
        top_matrices,
        bottom_matrices,
        np.stack([p11, p12, p22], axis=1),
        np.stack([q11, q12, q22], axis=1),
        top_multiplicity,
        bottom_multiplicity,
        twist,
        stats,
        length_scale,
    )


def search(config: SearchConfig) -> SearchResult:
    """Search canonical bilayer candidates using the general or restricted engine."""
    if not isinstance(config, SearchConfig):
        raise TypeError("search expects a SearchConfig")
    return _symmetric_search(config) if config.symmetric else _general_search(config)


#: Cells listed before the strain of larger ones is bounded; enough that the bound is tight.
_LISTED_AT_LEAST = 500


def search_smallest(config: SearchConfig, count: int) -> SearchResult:
    """The ``count`` smallest cells and the whole size--strain front, without the rest.

    A strained search of long cells accepts hundreds of thousands of them.  Two searches
    give the recorded ones exactly.  The first lists every cell up to a number of atoms
    that is raised until ``count`` cells fit under it.  A larger cell belongs to the front
    only if it is less strained than all of those, so the second one looks at every size
    but allows no more strain than the best of them (``Cellstine.Pareto.isRecord_iff_of_cap``
    and ``Cellstine.Pareto.lt_of_few_before``).

    When larger cells were left out ``stats["complete"]`` is false, and ``rank`` counts the
    returned cells only.
    """

    if config.is_rigid or config.symmetric or count <= 0:
        return search(config)
    top_area, bottom_area = (
        abs(float(np.linalg.det(basis))) for basis in (config.top_basis, config.bottom_basis)
    )
    lower, upper = config._band
    # Atoms per top primitive cell of a bilayer, at most, and the largest admissible cell.
    density = config.top_atoms + config.bottom_atoms * upper * top_area / bottom_area
    ceiling = density * config.max_length**2 / top_area * (1.0 + 1e-6) + 1.0
    if config.max_atoms is not None:
        ceiling = min(ceiling, config.max_atoms)
    wanted = max(int(count), _LISTED_AT_LEAST)
    cap = 64.0 * density
    started = time.perf_counter()
    while True:
        if cap >= ceiling:
            return search(config)
        small = search(replace(config, max_atoms=int(cap)))
        listed = len(small)
        if listed >= wanted:
            break
        # The number of cells grows about as the third power of their size.  Listing them
        # all is quicker than bounding them when few are left out.
        if listed and listed * (ceiling / cap) ** 3 < 20 * wanted:
            return search(config)
        cap *= min(4.0, max(1.3, (1.3 * wanted / max(listed, 1)) ** (1.0 / 3.0)))
    best = float(ranking_strain(small.principal_strains).min())
    parts = [(small, np.arange(len(small)))]
    share = best * (1.0 + 1e-6) / config._budget
    if best > _REL and share < 1.0:
        calm = search(
            replace(
                config,
                top_strain=config.top_strain * share,
                bottom_strain=config.bottom_strain * share,
            )
        )
        rows = np.flatnonzero(calm.atom_counts > int(cap))
        if len(rows):
            strain = ranking_strain(calm.principal_strains[rows])
            previous = np.minimum.accumulate(np.concatenate([[best], strain[:-1]]))
            parts.append((calm, rows[strain < previous]))
    stats = {
        **small.stats,
        "complete": False,
        "n_accepted": sum(len(rows) for _, rows in parts),
        "t_total": time.perf_counter() - started,
    }
    columns = {
        field.name: np.concatenate([getattr(part, field.name)[rows] for part, rows in parts])
        for field in fields(SearchResult)
        if field.name != "stats"
    }
    columns["rank"] = np.arange(1, stats["n_accepted"] + 1, dtype=np.int64)
    columns["pareto_optimal"] = np.concatenate(
        [small.pareto_optimal, np.ones(stats["n_accepted"] - len(small), dtype=bool)]
    )
    columns["sharing_fraction"] = np.full(stats["n_accepted"], config._sharing)
    stats["n_pareto"] = int(columns["pareto_optimal"].sum())
    return SearchResult(**columns, stats=stats)
