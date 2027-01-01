"""The judge used by ``benchmarks/compare_codes.py`` must not favour any code."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "compare_codes.py"
if not _PATH.is_file():
    pytest.skip("benchmarks are not part of this copy", allow_module_level=True)
_SPEC = importlib.util.spec_from_file_location("compare_codes", _PATH)
compare = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(compare)

GRAPHENE = compare.LAYERS["graphene"]
# The 21.787 degree cell: |3a + b| on both sides, 7 graphene cells per layer.
TOP, BOTTOM = np.array([[3, 1], [-1, 2]]), np.array([[3, 2], [-2, 1]])


def test_known_twisted_graphene_cell():
    key = compare.describe(GRAPHENE, GRAPHENE, TOP, BOTTOM, 10.0, 1e-6)
    assert key == (7, 7, 0, 0, 21787)


def test_same_cell_in_other_vectors_or_handedness_counts_once():
    change = np.array([[1, 1], [0, 1]])
    flip = np.array([[0, 1], [1, 0]])
    pairs = [(TOP, BOTTOM), (change @ TOP, change @ BOTTOM), (flip @ TOP, flip @ BOTTOM)]
    assert len(compare.distinct(GRAPHENE, GRAPHENE, pairs, 10.0, 1e-6)) == 1


def test_repeats_and_cells_outside_the_limits_do_not_count():
    assert compare.describe(GRAPHENE, GRAPHENE, 2 * TOP, 2 * BOTTOM, 50.0, 1e-6) is None
    assert compare.describe(GRAPHENE, GRAPHENE, TOP, BOTTOM, 6.0, 1e-6) is None
    mos2 = compare.LAYERS["MoS2"]
    four, five = np.diag([4, 4]), np.diag([5, 5])  # 5 graphene on 4 MoS2 cells: 2.7% strain
    assert compare.describe(GRAPHENE, mos2, five, four, 15.0, 0.02) is None
    assert compare.describe(GRAPHENE, mos2, five, four, 15.0, 0.03) is not None


@pytest.mark.parametrize("size", range(1, 40))
def test_reduction_ends_for_hexagonal_cells(size):
    turned = np.array([[size, 1], [-1, size - 1]]) @ GRAPHENE
    for shear in (-1, 0, 1):
        a, b = compare._reduce(np.array([[1, 0], [shear, 1]]) @ turned)
        assert np.linalg.norm(a) == pytest.approx(np.linalg.norm(b))


def test_twister_files_are_read_back(tmp_path):
    (tmp_path / "solutions").mkdir()
    (tmp_path / "solutions" / "Angle_21.8.out").write_text(
        "Twist angle:21.800000\n\n"
        "Superlattice (vector1 (n1,n2),vector2 (n1',n2')):\n3.000000000 2.000000000\n-2.000000000 1.000000000\n"
        "Superlattice (vector1 (m1,m2),vector2 (m1',m2')):\n3.000000000 1.000000000\n-1.000000000 2.000000000\n",
        encoding="utf-8")
    ((top, bottom),) = compare.read_twister(tmp_path)
    assert np.array_equal(top, TOP) and np.array_equal(bottom, BOTTOM)
    text = compare.twister_input(GRAPHENE, GRAPHENE, 10.0, 1e-6)
    assert "range_nm:" in text and "np." not in text


def test_cellmatch_table_is_read_back(tmp_path):
    # The first line of the output for the example shipped with CellMatch:
    # MoS2 (16 cells) on graphene (27 cells).
    line = "|      1  |        0.00269515  |      102  |     16   27  |     0   -4   -3   -3  |    -4    0   -3    6    |"
    (tmp_path / "results.dat").write_text("a b\n|  index  | strain |\n" + line + "\n", encoding="utf-8")
    ((top, bottom),) = compare.read_cellmatch(tmp_path / "results.dat")
    assert round(abs(np.linalg.det(top))) == 16
    assert round(abs(np.linalg.det(bottom))) == 27
