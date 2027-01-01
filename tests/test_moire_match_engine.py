"""The search that combines matched vectors must lose no cell.

``gram_matches`` settles a group of matches by an exact integer test and joins the rest.
These tests compare it with itself under a forced full join, and the limited search with
the full one; ``test_moire_reference_sweep.py`` compares it with a brute-force search.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from cellstine.moire.search import gram_matches
from cellstine.moire.search.gram import SearchConfig, search, search_smallest
from cellstine.moire.search.gram_pairs import _pair_orbit_keys
from cellstine.moire.search.results import shortlist_offsets
from conftest import hexagonal_basis


def cell(a: float, b: float, gamma: float = 90.0) -> np.ndarray:
    angle = math.radians(gamma)
    return np.array([[a, b * math.cos(angle)], [0.0, b * math.sin(angle)]])


GRAPHENE, MOS2 = hexagonal_basis(2.46), hexagonal_basis(3.16)
BILAYERS = {
    "twisted graphene": (GRAPHENE, GRAPHENE, 30.0, 0.0),
    "twisted graphene, strained": (GRAPHENE, GRAPHENE, 25.0, 1e-3),
    "twisted square": (cell(3.9, 3.9), cell(3.9, 3.9), 30.0, 0.0),
    "twisted oblique": (cell(3.1, 4.2, 77.0), cell(3.1, 4.2, 77.0), 30.0, 0.0),
    "graphene / MoS2": (GRAPHENE, MOS2, 20.0, 0.01),
    "graphene / black P": (GRAPHENE, cell(3.31, 4.38), 20.0, 0.01),
    "ReS2 / graphene": (cell(6.42, 6.52, 118.8), GRAPHENE, 25.0, 0.01),
}


def bilayer(name: str, **changes) -> SearchConfig:
    top, bottom, length, strain = BILAYERS[name]
    settings = {"top_atoms": 2, "bottom_atoms": 3, "max_length": length,
                "top_strain": strain, "bottom_strain": strain, **changes}
    return SearchConfig(top, bottom, **settings)


def orbits(config: SearchConfig, top: np.ndarray, bottom: np.ndarray) -> set[tuple[int, ...]]:
    return set(map(tuple, _pair_orbit_keys(top, bottom, config.top_group, config.bottom_group).tolist()))


@pytest.mark.parametrize("name", BILAYERS)
def test_settled_groups_lose_nothing_against_a_full_join(name, monkeypatch):
    config = bilayer(name)
    fast = search(config)
    everything = np.arange(10**7)
    monkeypatch.setattr(
        gram_matches, "_lone_lattices",
        lambda matches, spread: (everything[:0], everything[:0], everything[: len(matches)]),
    )
    joined = search(config)
    assert len(fast) == len(joined) > 0
    assert orbits(config, fast.top_matrices, fast.bottom_matrices) == orbits(
        config, joined.top_matrices, joined.bottom_matrices)


def test_rigid_bilayers_never_need_the_full_join():
    stats = search(bilayer("twisted graphene", max_length=60.0)).stats
    assert stats["n_joined_matches"] == 0
    assert stats["n_lone_cells"] == stats["n_accepted"] == 83


def test_long_rigid_searches_agree_with_the_symmetric_branch():
    general = search(bilayer("twisted graphene", max_length=150.0))
    symmetric = search(bilayer("twisted graphene", max_length=150.0, symmetric=True))
    assert len(general) == len(symmetric) == 514
    np.testing.assert_allclose(general.twist_degrees, symmetric.twist_degrees, atol=1e-7)


@pytest.mark.parametrize("decimals", (6, 5))
@pytest.mark.parametrize("strain", (1e-4, 1e-2))
def test_rounded_lattices_give_the_cells_of_exact_ones(decimals, strain):
    exact = SearchConfig(GRAPHENE, GRAPHENE, 20.0, strain, strain)
    rounded = SearchConfig(np.round(GRAPHENE, decimals), np.round(GRAPHENE, decimals), 20.0, strain, strain)
    assert len(search(rounded)) == len(search(exact))


@pytest.mark.parametrize("name", BILAYERS)
def test_the_match_angle_spread_bounds_every_accepted_cell(name):
    config = bilayer(name)
    result = search(config)
    spread = gram_matches.match_angle_spread(*config._band)
    top = config.top_basis @ result.top_matrices
    bottom = config.bottom_basis @ result.bottom_matrices
    turn = np.arctan2(bottom[:, 1], bottom[:, 0]) - np.arctan2(top[:, 1], top[:, 0])
    difference = np.abs(np.angle(np.exp(1j * (turn[:, 0] - turn[:, 1]))))
    assert np.all(difference <= spread + 1e-9)


@pytest.mark.parametrize("count", (10, 600))
@pytest.mark.parametrize("changes", (
    {"max_length": 50.0},
    {"max_length": 45.0, "top_strain": 0.0, "bottom_strain": 0.02},
    {"max_length": 50.0, "min_length": 30.0},
    {"max_length": 50.0, "min_twist_angle_deg": 5.0, "max_twist_angle_deg": 15.0},
    {"max_length": 60.0, "max_atoms": 900},
))
def test_a_limited_search_records_what_the_full_one_would(count, changes):
    config = bilayer("graphene / MoS2", **changes)
    full, limited = search(config), search_smallest(config, count)

    def rows(result):
        return [
            (int(result.atom_counts[i]), round(float(np.abs(result.principal_strains[i]).max()), 9),
             round(abs(float(result.twist_degrees[i])), 6), bool(result.pareto_optimal[i]))
            for i in shortlist_offsets(result, count)
        ]

    assert rows(limited) == rows(full)


def test_a_limited_search_says_when_it_left_cells_out():
    config = bilayer("graphene / MoS2", max_length=60.0)
    limited = search_smallest(config, 100)
    assert limited.stats["complete"] is False
    assert len(limited) < len(search(config))
    assert search_smallest(bilayer("graphene / MoS2"), 100).stats.get("complete", True)


def test_equal_strains_are_ranked_by_twist():
    result = search(bilayer("graphene / MoS2", max_length=40.0))
    strain = np.round(np.abs(result.principal_strains).max(axis=1), 12)
    twist = np.round(np.abs(np.radians(result.twist_degrees)), 10)
    tied = (np.diff(result.atom_counts) == 0) & (np.diff(strain) == 0)
    assert np.any(tied)
    assert np.all(np.diff(twist)[tied] >= 0)


@pytest.mark.parametrize("name", BILAYERS)
def test_cells_satisfy_the_statements_proved_in_lean(name):
    """``MatchAngle.lean``, ``LoneLattice.lean`` and ``MatchSelection.lean`` on real output."""

    config = bilayer(name)
    result = search(config)
    lower, upper = config._band
    top = config.top_basis @ result.top_matrices
    bottom = config.bottom_basis @ result.bottom_matrices

    # norm_matchAngle_sub_twist_le: each edge turns by the twist, give or take half the spread.
    half = 0.5 * gram_matches.match_angle_spread(lower, upper)
    turn = np.arctan2(bottom[:, 1], bottom[:, 0]) - np.arctan2(top[:, 1], top[:, 0])
    off = np.abs(np.angle(np.exp(1j * (turn - np.radians(result.twist_degrees)[:, None]))))
    assert np.all(off <= half + 1e-9)

    # edge_is_match, lower_mul_det_le, det_le_upper_mul: edges and areas agree in the band.
    for ratio in (np.sum(bottom**2, axis=1) / np.sum(top**2, axis=1),
                  (np.linalg.det(bottom) / np.linalg.det(top))[:, None]):
        assert np.all(ratio >= lower * (1 - 1e-9)) and np.all(ratio <= upper * (1 + 1e-9))

    # arg_mem_of_reduced, sqrt_three_mul_le_area: the shape of a reduced cell.
    edges = np.sqrt(np.sum(top**2, axis=1))
    area = np.linalg.det(top)
    assert np.all(area >= math.sqrt(3) / 2 * edges.prod(axis=1) * (1 - 1e-9))

    # isUnit_of_dvd_column: no edge of a primitive cell has a common divisor in both layers.
    stacked = np.concatenate([result.top_matrices, result.bottom_matrices], axis=1)
    assert np.all(np.gcd.reduce(stacked, axis=1) == 1)
