"""Band paths of monolayers and slabs, and of cells read from rounded POSCARs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from cellstine import Symmetry
from cellstine.cli.parsers import build_parser
from cellstine.core.kpath import band_path

EXAMPLES = Path(__file__).resolve().parents[1] / "input" / "examples"


def _kpath(monkeypatch, tmp_path, structure, **options):
    monkeypatch.chdir(tmp_path)
    result = Symmetry().kpath(str(structure), **options)
    return result, json.loads(Path(result.artifacts["kpath_json"]).read_text(encoding="utf-8"))


def test_graphene_gets_gamma_m_k_gamma_with_the_textbook_lengths(monkeypatch, tmp_path):
    result, payload = _kpath(monkeypatch, tmp_path, EXAMPLES / "graph.vasp", surface=True)
    assert result.summary["path"] == "GAMMA-M-K-GAMMA"
    a = 2.4553823471
    lengths = [segment["length"] for segment in payload["segments"]]
    expected = [2 * math.pi / (math.sqrt(3) * a), 2 * math.pi / (3 * a), 4 * math.pi / (3 * a)]
    np.testing.assert_allclose(lengths, expected, rtol=1e-6)
    lines = Path(result.artifacts["kpoints"]).read_text(encoding="utf-8").splitlines()
    assert all(float(line.split()[2]) == 0.0 for line in lines if "!" in line)


def test_rounded_lattice_vectors_do_not_split_a_zone_corner(monkeypatch, tmp_path):
    """Ten printed digits used to give seven copies of M, each 1e-5 away from it."""

    result, payload = _kpath(monkeypatch, tmp_path, EXAMPLES / "graph.vasp", surface=True)
    assert sorted(point["label"] for point in payload["points"]) == ["GAMMA", "K", "M"]
    assert "warnings" not in result.summary
    derived, _ = _kpath(monkeypatch, tmp_path, EXAMPLES / "graph.vasp", surface=True, use_standard=False)
    assert {point["label"] for point in _["points"]} >= {"GAMMA", "K", "M"}
    assert derived.summary["path"].startswith("GAMMA-M-K")


def test_the_three_dimensional_path_is_unchanged_without_the_flag(monkeypatch, tmp_path):
    result, _ = _kpath(monkeypatch, tmp_path, EXAMPLES / "graph.vasp")
    assert result.summary["path"] == "GAMMA-M-K-GAMMA-A-L-H-A|L-M|K-H"


@pytest.mark.parametrize(
    "lattice,expected",
    [
        (np.diag([3.0, 3.0, 20.0]), "GAMMA-X-M-GAMMA"),
        (np.diag([3.0, 4.0, 20.0]), "GAMMA-X-S-Y-GAMMA"),
    ],
)
def test_square_and_rectangular_layers_keep_their_planar_path(lattice, expected):
    path = band_path(lattice)
    flat = path.in_plane()
    assert flat.path_string() == expected
    assert len(flat.segment_strata) == len(flat.segments) == len(flat.segment_lengths())
    assert all(abs(point.fractional[2]) < 1e-8 for point in flat.points)


@pytest.mark.parametrize(
    "lattice",
    [
        [[2.3, 1.7, 0.0], [-2.3, 1.7, 0.0], [0.0, 0.0, 20.0]],  # centred rectangular
        [[3.0, 0.0, 0.0], [0.7, 4.1, 0.0], [0.0, 0.0, 20.0]],  # oblique
    ],
)
def test_layers_without_a_tabulated_path_still_get_one_through_gamma(lattice):
    path = band_path(np.array(lattice), in_plane=True)
    assert path.path_source == "derived"
    assert "GAMMA" in path.path_string()
    assert all(np.all(np.abs(run[:, 2]) < 1e-8) for run in path.walk_points)


def test_a_path_that_never_lies_in_the_plane_is_refused():
    path = band_path(np.diag([3.0, 3.0, 20.0]), path="GAMMA-Z")
    with pytest.raises(ValueError, match="--path"):
        path.in_plane()


def test_the_command_line_offers_the_flag():
    assert build_parser().parse_args(["symmetry", "kpath", "POSCAR", "--surface"]).surface is True
    assert build_parser().parse_args(["symmetry", "kpath", "POSCAR"]).surface is False
