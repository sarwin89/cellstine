"""Lattice primitives of the Gram-form search.

Gauge reduction of a basis, the vector shells of a metric, the point group of a
Gram form and Hermite normal forms.
"""

from __future__ import annotations

import math

import numpy as np

from ...core.reduction import gauss_reduction_multiplier
from .gram_config import SearchConfig

def _gram_of_basis(basis: np.ndarray) -> np.ndarray:
    return basis.T @ basis


def _internal_length_scale(config: SearchConfig) -> float:
    """Common power-of-two scale keeping metric products away from under/overflow."""
    reference = max(
        float(np.max(np.abs(config.top_basis))),
        float(np.max(np.abs(config.bottom_basis))),
        float(config.max_length),
    )
    _, exponent = math.frexp(reference)
    return math.ldexp(1.0, exponent - 1)


_gauss_reduction_multiplier = gauss_reduction_multiplier
"""Nearest shear, treating a roundoff-width ``|dot| = norm/2`` boundary as reduced."""


def _reduce_basis(basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lagrange--Gauss reduce columns, returning ``(basis @ gauge, gauge)``."""
    reduced = np.array(basis, dtype=float, copy=True)
    gauge = np.eye(2, dtype=np.int64)
    for _ in range(64):
        first_norm = float(reduced[:, 0] @ reduced[:, 0])
        second_norm = float(reduced[:, 1] @ reduced[:, 1])
        if first_norm > second_norm:
            reduced = reduced[:, ::-1].copy()
            gauge = gauge[:, ::-1].copy()
            first_norm = second_norm
        multiplier = _gauss_reduction_multiplier(
            float(reduced[:, 0] @ reduced[:, 1]), first_norm
        )
        if multiplier == 0:
            break
        reduced[:, 1] -= multiplier * reduced[:, 0]
        gauge[:, 1] -= multiplier * gauge[:, 0]
    else:
        raise ArithmeticError("Lagrange--Gauss basis reduction did not converge")
    if np.linalg.det(reduced) < 0.0:
        reduced[:, 1] *= -1.0
        gauge[:, 1] *= -1
    return reduced, gauge


def _lattice_vectors(metric: np.ndarray, radius_squared: float):
    g11, g12, g22 = float(metric[0, 0]), float(metric[0, 1]), float(metric[1, 1])
    determinant = g11 * g22 - g12 * g12
    m_max = int(np.floor(np.sqrt(radius_squared * g22 / determinant))) + 1
    n_max = int(np.floor(np.sqrt(radius_squared * g11 / determinant))) + 1
    m, n = np.meshgrid(
        np.arange(-m_max, m_max + 1, dtype=np.int64),
        np.arange(-n_max, n_max + 1, dtype=np.int64),
        indexing="ij",
    )
    m, n = m.ravel(), n.ravel()
    squared = g11 * m * m + 2.0 * g12 * m * n + g22 * n * n
    keep = (squared <= radius_squared) & ~((m == 0) & (n == 0))
    order = np.argsort(squared[keep], kind="stable")
    return np.stack([m[keep][order], n[keep][order]], axis=1), squared[keep][order]


def _gram_triples(metric: np.ndarray, first: np.ndarray, second: np.ndarray):
    g11, g12, g22 = float(metric[0, 0]), float(metric[0, 1]), float(metric[1, 1])

    def bilinear(left, right):
        return (
            g11 * left[:, 0] * right[:, 0]
            + g12 * (left[:, 0] * right[:, 1] + left[:, 1] * right[:, 0])
            + g22 * left[:, 1] * right[:, 1]
        )

    return bilinear(first, first), bilinear(first, second), bilinear(second, second)


def _point_group(metric: np.ndarray, tolerance: float = 1e-9) -> np.ndarray:
    g11, g12, g22 = float(metric[0, 0]), float(metric[0, 1]), float(metric[1, 1])
    scale = max(g11, g22)
    vectors, squared = _lattice_vectors(
        metric, scale * (1.0 + 10.0 * tolerance + 1e-12)
    )
    first = np.nonzero(np.abs(squared - g11) <= tolerance * scale)[0]
    second = np.nonzero(np.abs(squared - g22) <= tolerance * scale)[0]
    if first.size == 0 or second.size == 0:
        return np.eye(2, dtype=np.int64)[None, :, :]
    left_index, right_index = np.meshgrid(first, second, indexing="ij")
    left, right = vectors[left_index.ravel()], vectors[right_index.ravel()]
    cross = (
        g11 * left[:, 0] * right[:, 0]
        + g12 * (left[:, 0] * right[:, 1] + left[:, 1] * right[:, 0])
        + g22 * left[:, 1] * right[:, 1]
    )
    determinant = left[:, 0] * right[:, 1] - left[:, 1] * right[:, 0]
    keep = (np.abs(cross - g12) <= tolerance * scale) & (np.abs(determinant) == 1)
    return np.stack([left[keep], right[keep]], axis=2).astype(np.int64)


def _proper_subgroup(group: np.ndarray) -> np.ndarray:
    determinant = group[:, 0, 0] * group[:, 1, 1] - group[:, 0, 1] * group[:, 1, 0]
    return group[determinant > 0]


def _gauge_group(group: np.ndarray, gauge: np.ndarray) -> np.ndarray:
    """Express an integer point group in the Lagrange-reduced gauge.

    With ``A_reduced = A @ P`` an operation ``G`` of ``A`` acts as ``P^-1 G P``.
    """

    determinant = int(round(float(np.linalg.det(gauge))))
    if determinant not in (1, -1):  # pragma: no cover - gauges are always unimodular
        raise ValueError("gauge transform must be unimodular")
    inverse = determinant * np.array(
        [[gauge[1, 1], -gauge[0, 1]], [-gauge[1, 0], gauge[0, 0]]], dtype=np.int64
    )
    return inverse @ np.asarray(group, dtype=np.int64) @ gauge


def _bezout(left: np.ndarray, right: np.ndarray):
    """Vectorised extended Euclid: ``x * left + y * right = gcd(left, right) >= 0``.

    The recursion is run on a shrinking index set rather than on the whole array,
    so the cost is the *total* number of Euclid steps instead of the array length
    times the worst-case number of steps.  The arithmetic is exact integer
    arithmetic and is unchanged by the compaction.
    """

    old_r = np.ascontiguousarray(left, dtype=np.int64).copy()
    r = np.ascontiguousarray(right, dtype=np.int64).copy()
    old_s, s = np.ones_like(old_r), np.zeros_like(old_r)
    old_t, t = np.zeros_like(old_r), np.ones_like(old_r)
    active = np.flatnonzero(r)
    while active.size:
        remainder, previous = r[active], old_r[active]
        quotient = previous // remainder
        old_r[active], r[active] = remainder, previous - quotient * remainder
        coefficient, previous_coefficient = s[active], old_s[active]
        old_s[active], s[active] = (
            coefficient,
            previous_coefficient - quotient * coefficient,
        )
        coefficient, previous_coefficient = t[active], old_t[active]
        old_t[active], t[active] = (
            coefficient,
            previous_coefficient - quotient * coefficient,
        )
        active = active[r[active] != 0]
    sign = np.where(old_r < 0, -1, 1)
    return old_s * sign, old_t * sign


def _hermite_normal_form(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    a, c = first[:, 0].astype(np.int64), first[:, 1].astype(np.int64)
    b, d = second[:, 0].astype(np.int64), second[:, 1].astype(np.int64)
    determinant = np.abs(a * d - b * c)
    h22 = np.gcd(c, d)
    h11 = determinant // np.where(h22 == 0, 1, h22)
    x, y = _bezout(c, d)
    h12 = (x * a + y * b) % np.where(h11 == 0, 1, h11)
    return np.stack([h11, h12, h22], axis=1)


def _lexicographic_min_pair(best: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """Row-wise lexicographic minimum of two equally shaped key tables."""

    less = np.zeros(best.shape[0], dtype=bool)
    equal = np.ones(best.shape[0], dtype=bool)
    for column in range(best.shape[1]):
        less |= equal & (candidate[:, column] < best[:, column])
        equal &= candidate[:, column] == best[:, column]
        if not equal.any():
            break
    return np.where(less[:, None], candidate, best)


def _lexicographic_minimum(stack: np.ndarray) -> np.ndarray:
    best = stack[0].copy()
    for candidate in stack[1:]:
        best = _lexicographic_min_pair(best, candidate)
    return best


def _first_per_key(keys: np.ndarray) -> np.ndarray:
    """Sorted index of the first row of every distinct key row."""

    if len(keys) == 0:
        return np.zeros(0, dtype=np.int64)
    if keys.dtype == np.int64 and keys.ndim == 2:
        first = _first_per_hashed_key(keys)
        if first is not None:
            return first
    contiguous = np.ascontiguousarray(keys)
    view = contiguous.view(np.dtype((np.void, keys.dtype.itemsize * keys.shape[1]))).ravel()
    _, first = np.unique(view, return_index=True)
    return np.sort(first)


def _first_per_hashed_key(keys: np.ndarray) -> np.ndarray | None:
    """:func:`_first_per_key` through a 64-bit hash, or ``None`` on a collision.

    ``np.unique`` on a void view sorts with a generic byte comparison; a
    stable sort of one integer hash is several times cheaper.  Every row is
    then compared with the first row of its hash group, so a collision between
    two different keys is detected exactly and handed back to the slow path.
    """

    mixed = np.zeros(len(keys), dtype=np.uint64)
    multiplier = np.uint64(0x9E3779B97F4A7C15)
    shift = np.uint64(31)
    with np.errstate(over="ignore"):
        for column in np.ascontiguousarray(keys).view(np.uint64).T:
            mixed = (mixed ^ column) * multiplier
            mixed ^= mixed >> shift
    order = np.argsort(mixed, kind="stable")
    sorted_hashes = mixed[order]
    starts = np.flatnonzero(np.concatenate([[True], sorted_hashes[1:] != sorted_hashes[:-1]]))
    first = order[starts]
    lengths = np.diff(np.append(starts, len(order)))
    if not np.array_equal(keys[order], keys[np.repeat(first, lengths)]):
        return None
    return np.sort(first)


def _vector_orbit_representatives(vectors: np.ndarray, group: np.ndarray) -> np.ndarray:
    if len(vectors) == 0 or len(group) <= 1:
        return np.ones(len(vectors), dtype=bool)
    best = _lexicographic_minimum(np.stack([vectors @ symmetry.T for symmetry in group]))
    return np.all(best == vectors, axis=1)


def _expand(low: np.ndarray, high: np.ndarray, query_indices: np.ndarray):
    counts = high - low
    total = int(counts.sum())
    if total == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    starts = np.repeat(low, counts)
    base = np.repeat(np.cumsum(counts) - counts, counts)
    return np.repeat(query_indices, counts), starts + (np.arange(total) - base)
