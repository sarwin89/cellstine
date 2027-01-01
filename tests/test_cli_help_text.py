"""Every handle explains itself, and the bilayer table reads in physical terms."""

from __future__ import annotations

import argparse

import pytest

from cellstine.cli.parsers import build_parser
from cellstine.core.previews import format_bilayer_candidates


def _options(parser, prefix=""):
    parser.format_help()  # raises on a malformed percent sign
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, child in action.choices.items():
                yield from _options(child, f"{prefix}{name} ")
        else:
            yield f"{prefix}{action.dest}", action.help


def test_no_option_is_left_without_help():
    options = list(_options(build_parser()))
    assert len(options) > 250
    assert [name for name, text in options if not text] == []


def _candidate(**changes):
    values = {
        "index": 1, "rank": 1, "angle_deg": 21.7867893, "moire_a": 6.4963, "moire_b": 6.4963,
        "moire_gamma_deg": 120.0, "top_atom_count": 14, "bottom_atom_count": 14, "atom_count": 28,
        "strain": [1e-17, -1e-17], "top_layer_strain": [-1e-17, 1e-17], "bottom_layer_strain": [0.0, 0.0],
        "pareto_optimal": True, "loewner_borderline": False, "loewner_certified": True,
        "top_matrix": [[3, 1], [-1, 2]], "bottom_matrix": [[3, 2], [-2, 1]],
    }
    return {**values, **changes}


def test_the_bilayer_table_shows_signed_strain_and_never_negative_zero():
    text = format_bilayer_candidates([_candidate()])
    assert "-0.000" not in text
    assert "21.7868" in text and "[[3, 1], [-1, 2]]" in text
    assert "at the strain limit" not in text
    strained = format_bilayer_candidates(
        [_candidate(strain=[0.0127, 0.0127], top_layer_strain=[0.00637, 0.00637],
                    bottom_layer_strain=[-0.00637, -0.00637], loewner_borderline=True)]
    )
    assert "+0.637" in strained and "-0.637" in strained
    assert "at the strain limit" in strained


def test_a_missing_file_is_one_line_and_not_a_traceback(capsys, tmp_path):
    from cellstine.cli.main import main

    missing = tmp_path / "missing.vasp"
    for argv in (
        ["--plain", "moire", "search", str(missing), str(missing), "--length", "10", "--rigid"],
        ["--plain", "symmetry", "analyse", str(missing)],
        ["--plain", "view", str(missing)],
    ):
        assert main(argv) == 2
        error = capsys.readouterr().err.strip()
        assert error.startswith("cellstine: error: no such file: ") and "missing.vasp" in error
        assert len(error.splitlines()) == 1


def test_a_missing_optional_package_says_what_to_install(monkeypatch, capsys):
    import importlib

    main_module = importlib.import_module("cellstine.cli.main")

    def without_matplotlib(args):
        raise RuntimeError("Matplotlib is required") from ImportError("matplotlib")

    monkeypatch.setattr(main_module, "execute_namespace", without_matplotlib)
    assert main_module.main(["--plain", "view", "POSCAR"]) == 2
    assert capsys.readouterr().err.strip() == "cellstine: error: Matplotlib is required"

    def broken(args):
        raise RuntimeError("a fault")

    monkeypatch.setattr(main_module, "execute_namespace", broken)
    with pytest.raises(RuntimeError, match="a fault"):
        main_module.main(["--plain", "view", "POSCAR"])
