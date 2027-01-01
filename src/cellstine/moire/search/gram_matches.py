"""Accepted supercell pairs from matched lattice vectors.

A *match* is a pair ``(v, w)`` of a top and a bottom lattice vector whose lengths agree
within the strain band, together with the angle ``phi`` that turns ``v`` onto ``w``.  The
columns of every acceptable pair ``(M, N)`` are two matches, so it is enough to combine
matches.  Two facts keep that cheap without a trial angle and without losing a cell.

**Angles agree.**  Let ``F = R U`` carry the top cell onto the bottom one, with the principal
stretches of ``U`` in ``[sqrt(lower), sqrt(upper)]``.  ``U`` turns a vector by at most
``asin((k - 1) / (k + 1))`` with ``k`` the ratio of its stretches, so the two columns have
angles within twice that of each other (:func:`match_angle_spread`).

**Lone lattices.**  Sort the matches by angle and cut wherever the gap exceeds that spread;
no acceptable pair straddles a cut.  If every match of a group is an integer combination of
its two shortest independent ones -- tested in exact integer arithmetic -- every pair drawn
from the group spans a sublattice of that one cell, which is therefore the only primitive
cell there.  Without strain this settles essentially every group, and the cost is set by the
number of vectors instead of the number of supercells.  Groups that fail the test, as they
do when strain blurs neighbouring angles together, are joined pair by pair.

The Loewner inequalities still decide acceptance.  This module only proposes pairs.  That it
proposes every primitive pair is proved, for exact numbers, in
``proofs/RequestProject/MatchSearch.lean``: ``Cellstine.exists_listed_near`` for the angles and
``Cellstine.settled_group_complete`` for lone lattices.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .gram_config import SearchConfig, _SLACK, _TWO_PI
from .gram_lattice import _expand, _lattice_vectors, _vector_orbit_representatives
from .gram_pairs import _loewner_mask

#: Rows expanded at once, which bounds the memory of a wide search.
_CHUNK = 2_000_000
#: Relative error to which a layer symmetry may hold, in radians for an angle.  It covers
#: the 1e-5 that ``gram_config`` accepts for a lattice read from a rounded file: the image
#: of a shortest vector may then be slightly longer than the shortest one.
_ANGLE_PAD = 5e-5
#: Rounding of a match angle itself, in radians.
_ANGLE_ROUNDING = 1e-11
#: Sectors of the second vector's direction.
_SECTORS = 24


def match_angle_spread(lower: float, upper: float) -> float:
    """Largest angle between two matches that belong to one acceptable pair."""

    ratio = math.sqrt(upper / lower)
    return 2.0 * math.asin((ratio - 1.0) / (ratio + 1.0))


@dataclass
class _Matches:
    """Parallel arrays: top and bottom vectors, their squared lengths, match angle."""

    top: np.ndarray
    bottom: np.ndarray
    p: np.ndarray
    q: np.ndarray
    angle: np.ndarray
    direction: np.ndarray

    def __len__(self) -> int:
        return len(self.angle)

    def take(self, rows) -> _Matches:
        return _Matches(*(getattr(self, name)[rows] for name in self.__dataclass_fields__))


def _direction(basis: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    cartesian = vectors.astype(float) @ basis.T
    return np.arctan2(cartesian[:, 1], cartesian[:, 0])


def _wrapped(angle: np.ndarray) -> np.ndarray:
    return angle - _TWO_PI * np.round(angle / _TWO_PI)


def _matches(top_basis, bottom_basis, max_squared, lower, upper, angle_mask) -> _Matches:
    """Every match up to ``max_squared`` whose angle passes ``angle_mask``."""

    v, p = _lattice_vectors(top_basis.T @ top_basis, max_squared)
    w, q = _lattice_vectors(bottom_basis.T @ bottom_basis, upper * max_squared * (1.0 + _SLACK))
    v_direction, w_direction = _direction(top_basis, v), _direction(bottom_basis, w)
    low = np.searchsorted(q, lower * p * (1.0 - _SLACK), side="left")
    high = np.searchsorted(q, upper * p * (1.0 + _SLACK), side="right")
    ends = np.cumsum(high - low)
    parts = []
    start = 0
    while start < len(v):
        done = ends[start - 1] if start else 0
        stop = max(start + 1, int(np.searchsorted(ends, done + _CHUNK, side="right")))
        left, right = _expand(low[start:stop], high[start:stop], np.arange(start, stop))
        angle = _wrapped(w_direction[right] - v_direction[left])
        keep = angle_mask(angle)
        parts.append((left[keep], right[keep], angle[keep]))
        start = stop
    left, right, angle = (
        (np.concatenate([part[column] for part in parts]) for column in range(3))
        if parts
        else (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0))
    )
    return _Matches(v[left], w[right], p[left], q[right], angle, v_direction[left])


def _close_circle(matches: _Matches, spread: float) -> _Matches:
    """Repeat the matches next to a half turn on its other side."""

    edge = np.flatnonzero(np.abs(matches.angle) >= math.pi - spread - _ANGLE_PAD)
    if not edge.size:
        return matches
    repeated = matches.take(edge)
    repeated.angle = repeated.angle - _TWO_PI * np.sign(repeated.angle)
    return _Matches(
        *(
            np.concatenate([getattr(matches, name), getattr(repeated, name)])
            for name in matches.__dataclass_fields__
        )
    )


def _cross(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return left[:, 0] * right[:, 1] - left[:, 1] * right[:, 0]


def _lone_lattices(matches: _Matches, spread: float):
    """Split angle-sorted matches into settled cells and rows that need the join.

    Returns ``(first, second, unsettled)``: row indices of the two shortest independent
    matches of every group they generate, and the rows of the groups they do not.
    """

    count = len(matches)
    group = np.concatenate(
        [[0], np.cumsum(np.diff(matches.angle) > spread + _ANGLE_ROUNDING)]
    )
    groups = int(group[-1]) + 1
    order = np.lexsort((matches.p, group))
    starts = np.searchsorted(group, np.arange(groups))
    shortest = order[starts]
    first_of_row = shortest[group]
    # Matches come with their negatives, so the second vector can always be taken on
    # the left of the first one.
    left_turn = _cross(matches.top[first_of_row], matches.top) > 0
    candidates = order[left_turn[order]]
    second = np.full(groups, -1, dtype=np.int64)
    found, position = np.unique(group[candidates], return_index=True)
    second[found] = candidates[position]

    pairs = second >= 0
    rows = np.flatnonzero(pairs[group])
    a, b = first_of_row[rows], second[group[rows]]
    determinant = _cross(matches.top[a], matches.top[b])
    x = _cross(matches.top[rows], matches.top[b])
    y = _cross(matches.top[a], matches.top[rows])
    spanned = (x % determinant == 0) & (y % determinant == 0)
    spanned &= np.all(
        x[:, None] * matches.bottom[a] + y[:, None] * matches.bottom[b]
        == determinant[:, None] * matches.bottom[rows],
        axis=1,
    )
    settled = pairs.copy()
    settled[group[rows[~spanned]]] = False
    keep = np.flatnonzero(settled)
    unsettled = np.flatnonzero((pairs & ~settled)[group]) if count else np.zeros(0, np.int64)
    return shortest[keep], second[keep], unsettled


def _joined(matches: _Matches, first_rows, spread, top_metric, accept):
    """Pairs of matches forming a reduced top cell that ``accept`` takes, by sector."""

    width = _TWO_PI / _SECTORS
    stride = 4.0 * _TWO_PI
    sector = np.floor(np.mod(matches.direction, _TWO_PI) / width).astype(np.int64) % _SECTORS
    key = sector * stride + matches.angle
    order = np.argsort(key, kind="stable")
    key = key[order]
    reach = spread + _ANGLE_ROUNDING
    # 2 |v1.v2| <= |v1|^2 <= |v2|^2 puts the second vector between 60 and 120 degrees.
    lowest = np.floor(
        (np.mod(matches.direction[first_rows], _TWO_PI) + math.pi / 3.0 - _ANGLE_PAD) / width
    ).astype(np.int64)
    g11, g12, g22 = top_metric[0, 0], top_metric[0, 1], top_metric[1, 1]
    found_first, found_second = [], []
    for offset in range(int(math.ceil(math.pi / 3.0 / width)) + 2):
        base = ((lowest + offset) % _SECTORS) * stride + matches.angle[first_rows]
        low = np.searchsorted(key, base - reach, side="left")
        high = np.searchsorted(key, base + reach, side="right")
        ends = np.cumsum(high - low)
        start = 0
        while start < len(first_rows):
            done = ends[start - 1] if start else 0
            stop = max(start + 1, int(np.searchsorted(ends, done + _CHUNK, side="right")))
            one, two = _expand(low[start:stop], high[start:stop], first_rows[start:stop])
            start = stop
            two = order[two]
            p11, p22 = matches.p[one], matches.p[two]
            keep = np.flatnonzero(p11 <= p22 * (1.0 + _ANGLE_PAD))
            one, two, p11, p22 = one[keep], two[keep], p11[keep], p22[keep]
            a, b = matches.top[one, 0], matches.top[one, 1]
            c, d = matches.top[two, 0], matches.top[two, 1]
            p12 = a * (g11 * c + g12 * d) + b * (g12 * c + g22 * d)
            keep = (2.0 * np.abs(p12) <= p11 * (1.0 + _ANGLE_PAD)) & (a * d - b * c > 0)
            keep = np.flatnonzero(keep)
            one, two = one[keep], two[keep]
            keep = accept(one, two, p11[keep], p12[keep], p22[keep])
            found_first.append(one[keep])
            found_second.append(two[keep])
    empty = np.zeros(0, dtype=np.int64)
    return (
        np.concatenate(found_first) if found_first else empty,
        np.concatenate(found_second) if found_second else empty,
    )


def matched_pairs(
    config: SearchConfig,
    top_basis: np.ndarray,
    bottom_basis: np.ndarray,
    max_squared: float,
    angle_mask,
    common_top_group: np.ndarray,
    max_area: float = math.inf,
):
    """Return ``(M, N, top Gram, bottom Gram, counts)`` for every acceptable pair.

    ``M`` is reduced and right handed.  Of pairs related by a layer symmetry or by a change
    of cell basis at least one is returned; ``angle_mask`` must keep one representative of
    each angle, and ``common_top_group`` holds the top rotations the bottom layer shares.
    ``max_area`` bounds the top cell and only saves work.
    """

    lower, upper = config._band
    spread = match_angle_spread(lower, upper)
    top_metric, bottom_metric = top_basis.T @ top_basis, bottom_basis.T @ bottom_basis
    matches = _matches(top_basis, bottom_basis, max_squared, lower, upper, angle_mask)
    matches = _close_circle(matches, spread)
    matches = matches.take(np.argsort(matches.angle, kind="stable"))

    def bottom_gram(one, two):
        u, v = matches.bottom[one], matches.bottom[two]
        q12 = u[:, 0] * (bottom_metric[0, 0] * v[:, 0] + bottom_metric[0, 1] * v[:, 1]) + u[
            :, 1
        ] * (bottom_metric[0, 1] * v[:, 0] + bottom_metric[1, 1] * v[:, 1])
        return matches.q[one], q12, matches.q[two]

    def accept(one, two, p11, p12, p22):
        keep = _cross(matches.bottom[one], matches.bottom[two]) > 0
        return keep & _loewner_mask(
            p11, p12, p22, *bottom_gram(one, two), lower, upper, 1e-9 * p11 * p22
        )

    def top_cross(one, two):
        u, v = matches.top[one], matches.top[two]
        return u[:, 0] * (top_metric[0, 0] * v[:, 0] + top_metric[0, 1] * v[:, 1]) + u[
            :, 1
        ] * (top_metric[0, 1] * v[:, 0] + top_metric[1, 1] * v[:, 1])

    first = second = np.zeros(0, dtype=np.int64)
    pending = np.arange(len(matches))
    if config.primitive_only and len(matches):
        first, second, pending = _lone_lattices(matches, spread)
        keep = accept(
            first, second, matches.p[first], top_cross(first, second), matches.p[second]
        )
        first, second = first[keep], second[keep]
    settled = len(first)
    if len(pending):
        rest = matches.take(pending)
        leading = _vector_orbit_representatives(rest.top, common_top_group)
        # A reduced cell has an area of at least sqrt(3)/2 |v1| |v2|.
        leading &= rest.p <= max_area * (2.0 / math.sqrt(3.0)) * (1.0 + _ANGLE_PAD)
        if config.primitive_only:
            # A common divisor of (v, w) would divide the coincidence index.
            divisor = np.gcd(np.gcd(rest.top[:, 0], rest.top[:, 1]),
                             np.gcd(rest.bottom[:, 0], rest.bottom[:, 1]))
            leading &= divisor == 1
        one, two = _joined(
            rest,
            np.flatnonzero(leading),
            spread,
            top_metric,
            lambda a, b, p11, p12, p22: accept(pending[a], pending[b], p11, p12, p22),
        )
        first = np.concatenate([first, pending[one]])
        second = np.concatenate([second, pending[two]])
    return (
        np.stack([matches.top[first], matches.top[second]], axis=2),
        np.stack([matches.bottom[first], matches.bottom[second]], axis=2),
        np.stack([matches.p[first], top_cross(first, second), matches.p[second]], axis=1),
        np.stack(bottom_gram(first, second), axis=1),
        {"n_matches": len(matches), "n_lone_cells": settled, "n_joined_matches": len(pending)},
    )
