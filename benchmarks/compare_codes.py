"""Compare CELLSTINE with other published codes on dissimilar pairs of layers.

    python benchmarks/compare_codes.py                 # all pairs, all installed codes
    python benchmarks/compare_codes.py --limit 120     # seconds allowed per search
    python benchmarks/compare_codes.py --pairs "graphene / MoS2" --lengths 10 20 40 80
                                                       # time against cell size

The question put to every code is the same: *list the commensurate cells of two
layers whose moire vectors are at most L and whose principal strain between the
layers is at most e*.  Only the two in-plane lattices are given, so no code can
profit from atomic positions.

The other codes are the released packages, called through their own interfaces:

* pymatgen, ``ZSLGenerator``: Zur-McGill matching, no angle scan;
* hetbuilder, ``CoincidenceAlgorithm``: C++, scans the twist angle;
* supercell-core, ``Heterostructure.opt``: scans the angle, best cell per angle;
* MLM, ``fastscan.run_and_filter``: scans the angle and rounds every lattice vector,
  many cells per angle for given angles between the supercell vectors.  It is
  imported from the source folder named by ``MLM_HOME``.  Its optional strain fit,
  which takes far longer than the search, is not timed;
* Twister, ``SRC/get_angle.py``: scans the angle, smallest cells per angle, for one
  angle between the supercell vectors.  It is run as its authors distribute it,
  from the folder named by ``TWISTER_HOME``, with the Python named by
  ``TWISTER_PYTHON`` (it needs mpi4py and a NumPy older than 1.24);
* CellMatch, ``match_cells.py``: all cells for one given angle, so it is run once
  per angle.  The original script (CPC library, AEYD_v1_0) is run unchanged from
  the folder named by ``CELLMATCH_HOME``, with the Python 2.7 named by
  ``CELLMATCH_PYTHON``.

A code that is not installed is skipped.  Settings are chosen so that a code can
reach every cell asked for and does no more work than that needs.

What a code returns is judged by :func:`describe`, which uses only the integer
supercell matrices and the input lattices.  It recomputes strain, twist and cell
shape, and drops repeats of a smaller cell.  ``found`` counts the distinct cells
that remain, and ``share`` compares them with the union over all codes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from functools import partial
from pathlib import Path

import numpy as np

_SOURCE = Path(__file__).resolve().parents[1] / "src"
if (_SOURCE / "cellstine").is_dir():  # a source checkout: time this copy
    sys.path.insert(0, str(_SOURCE))


def _cell(a: float, b: float, gamma: float) -> np.ndarray:
    """In-plane lattice vectors as rows."""

    angle = math.radians(gamma)
    return np.array([[a, 0.0], [b * math.cos(angle), b * math.sin(angle)]])


#: In-plane lattice constants (Ang, degrees), rounded from the experimental literature.
LAYERS = {
    "graphene": _cell(2.46, 2.46, 120.0),
    "hBN": _cell(2.504, 2.504, 120.0),
    "MoS2": _cell(3.16, 3.16, 120.0),
    "FeSe": _cell(3.77, 3.77, 90.0),
    "SrTiO3(001)": _cell(3.905, 3.905, 90.0),
    "black P": _cell(3.31, 4.38, 90.0),
    "1T'-WTe2": _cell(3.48, 6.25, 90.0),
    "ReS2": _cell(6.42, 6.52, 118.9),
}

#: top, bottom, longest vector (Ang), largest strain between the layers.
PAIRS = {
    "twisted graphene": ("graphene", "graphene", 25.0, 1e-6),
    "graphene / hBN": ("graphene", "hBN", 20.0, 0.02),
    "graphene / MoS2": ("graphene", "MoS2", 25.0, 0.02),
    "FeSe / SrTiO3(001)": ("FeSe", "SrTiO3(001)", 25.0, 0.04),
    "graphene / FeSe": ("graphene", "FeSe", 25.0, 0.02),
    "graphene / black P": ("graphene", "black P", 25.0, 0.02),
    "1T'-WTe2 / MoS2": ("1T'-WTe2", "MoS2", 25.0, 0.02),
    "ReS2 / graphene": ("ReS2", "graphene", 30.0, 0.02),
}
#: ``CELLSTINE --symmetric`` is run only when named: it lists the cells that keep
#: the common rotation axis, which is every cell of an unstrained hexagonal bilayer.
#: ``CELLSTINE, 500 cells`` asks for the shortlist ``--max-candidates 500`` saves: the
#: smallest cells and the best strain at every size.
CODES = ("CELLSTINE", "pymatgen", "hetbuilder", "supercell-core", "MLM", "Twister", "CellMatch")
ANGLE_STEP = 0.1  # degrees, for the codes that scan


def rotation_order(cell: np.ndarray) -> int:
    a, b = np.linalg.norm(cell, axis=1)
    cosine = abs(float(cell[0] @ cell[1]) / (a * b))
    if abs(a - b) < 1e-9 * a and abs(cosine - 0.5) < 1e-9:
        return 6
    if abs(a - b) < 1e-9 * a and cosine < 1e-9:
        return 4
    return 2


def angle_period(top: np.ndarray, bottom: np.ndarray) -> float:
    return 360.0 / math.lcm(rotation_order(top), rotation_order(bottom))


def scan_range(top: np.ndarray, bottom: np.ndarray) -> float:
    """Angles that must be scanned: half a period if a mirror relates +t and -t."""

    def mirrored(cell):
        a, b = np.linalg.norm(cell, axis=1)
        cosine = abs(float(cell[0] @ cell[1]) / (a * b))
        return abs(a - b) < 1e-9 * a or cosine < 1e-9

    period = angle_period(top, bottom)
    return 0.5 * period if mirrored(top) and mirrored(bottom) else period


def _reduce(rows: np.ndarray) -> np.ndarray:
    a, b = rows[0].copy(), rows[1].copy()
    while True:
        if a @ a > b @ b:
            a, b = b, a
        overlap = float(a @ b) / float(a @ a)
        if abs(overlap) <= 0.5 + 1e-9:  # a 120 degree cell sits exactly at one half
            return np.array([a, b])
        shift = round(overlap)
        b = b - shift * a


#: Changes of basis with entries -1, 0, 1 that reverse handedness.
_RELABELLINGS = [
    np.array([[a, b], [c, d]])
    for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) for d in (-1, 0, 1)
    if a * d - b * c == -1
]


def describe(top, bottom, m, n, length, strain):
    """Signature of the cell ``m @ top = n @ bottom`` (rows), or ``None`` if outside the limits."""

    m, n = np.asarray(m, dtype=np.int64), np.asarray(n, dtype=np.int64)
    dm = int(m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0])
    dn = int(n[0, 0] * n[1, 1] - n[0, 1] * n[1, 0])
    if dm == 0 or dn == 0:
        return None
    if dm * dn < 0:
        # Matched by side lengths and angle only, with opposite handedness: name
        # the bottom vectors anew so that a rotation can carry one cell onto the
        # other, choosing the naming that needs the least strain.
        def strain_with(renamed):
            stretches = np.linalg.svd(np.linalg.solve(m @ top, renamed @ bottom))[1]
            return float(np.max(np.abs(np.log(stretches))))

        n = min((k @ n for k in _RELABELLINGS), key=strain_with)
    columns = np.concatenate([m, n], axis=1)
    divisor = 0
    for i in range(4):
        for j in range(i + 1, 4):
            divisor = math.gcd(divisor, int(columns[0, i] * columns[1, j] - columns[1, i] * columns[0, j]))
    if divisor != 1:
        return None  # a repeat of a smaller cell
    u, v = m @ top, n @ bottom
    deformation = np.linalg.solve(u, v).T  # columns: bottom cell = deformation @ top cell
    left, stretch, right = np.linalg.svd(deformation)
    logs = np.log(stretch)
    if np.max(np.abs(logs)) > strain * (1 + 1e-6) + 1e-9:
        return None
    a, b = _reduce(u)
    la, lb = np.linalg.norm(a), np.linalg.norm(b)
    gamma = math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b) / (la * lb)))))
    if max(la, lb) > length * (1 + 1e-9) or not 25.0 <= gamma <= 155.0 or max(la, lb) / min(la, lb) > 12.0:
        return None
    turn = left @ right
    twist = math.degrees(math.atan2(turn[1, 0], turn[0, 0]))
    period = angle_period(top, bottom)
    twist = abs(twist - period * round(twist / period))
    return abs(dm), abs(dn), round(1e5 * logs[0]), round(1e5 * logs[1]), round(1e3 * twist)


def distinct(top, bottom, pairs, length, strain):
    once = {(*np.ravel(m).astype(int).tolist(), *np.ravel(n).astype(int).tolist()) for m, n in pairs}
    keys = (describe(top, bottom, np.reshape(row[:4], (2, 2)), np.reshape(row[4:], (2, 2)), length, strain)
            for row in once)
    return {key for key in keys if key is not None}


def same(key, others) -> bool:
    """Whether ``key`` is in ``others`` up to the last rounded digit."""

    a, b, e1, e2, t = key
    return any((a, b, e1 + i, e2 + j, t + k) in others for i in (0, -1, 1) for j in (0, -1, 1) for k in (0, -1, 1))


# --------------------------------------------------------------------- the codes


def run_cellstine(top, bottom, length, strain, symmetric=False, count=0):
    from cellstine.moire.search import gram

    start = time.perf_counter()
    config = gram.SearchConfig(top_basis=top.T, bottom_basis=bottom.T, max_length=length,
                               top_strain=0.5 * strain, bottom_strain=0.5 * strain, symmetric=symmetric)
    result = gram.search_smallest(config, count) if count else gram.search(config)
    seconds = time.perf_counter() - start
    return seconds, [(m.T, n.T) for m, n in zip(result.top_matrices, result.bottom_matrices)]


def run_pymatgen(top, bottom, length, strain):
    from pymatgen.analysis.interfaces.substrate_analyzer import ZSLGenerator

    # The area limit is the largest cell CELLSTINE lists, the least work that can
    # still reach all of them; the tolerances are the widest a strain ``e`` allows.
    _, known = run_cellstine(top, bottom, length, strain)
    unit = abs(np.linalg.det(top))
    other = abs(np.linalg.det(bottom))
    area = max((max(abs(np.linalg.det(m)) * unit, abs(np.linalg.det(n)) * other) for m, n in known),
               default=length * length)
    ratio = max(unit / other, other / unit)
    finder = ZSLGenerator(max_area=area * 1.001 + max(unit, other),
                          max_area_ratio_tol=max(1e-9, ratio * math.expm1(2 * strain)),
                          max_length_tol=max(1e-9, math.expm1(strain)), max_angle_tol=max(1e-9, 2.5 * strain))
    top3 = np.column_stack([top, np.zeros(2)])
    bottom3 = np.column_stack([bottom, np.zeros(2)])
    start = time.perf_counter()
    matches = list(finder(top3, bottom3))
    seconds = time.perf_counter() - start
    found = []
    for match in matches:
        film, substrate = np.asarray(match.film_sl_vectors)[:, :2], np.asarray(match.substrate_sl_vectors)[:, :2]
        found.append((np.rint(film @ np.linalg.inv(top)), np.rint(substrate @ np.linalg.inv(bottom))))
    return seconds, found


def _reach(top, bottom, length):
    """Largest lattice coefficient a vector of ``length`` can need."""

    return max(int(math.ceil(length * np.linalg.norm(np.linalg.inv(cell), axis=0).max())) for cell in (top, bottom))


def run_hetbuilder(top, bottom, length, strain):
    from ase import Atoms
    from hetbuilder.algorithm import CoincidenceAlgorithm

    def layer(cell):
        box = np.zeros((3, 3))
        # It checks that a layer is bonded in the plane and has over 25 Ang of
        # vacuum: one large atom per cell passes for every lattice used here.
        box[:2, :2], box[2, 2] = cell, 40.0
        return Atoms("Cs", positions=[[0.0, 0.0, 20.0]], cell=box, pbc=True)

    angles = list(np.arange(0.0, scan_range(top, bottom) + 0.5 * ANGLE_STEP, ANGLE_STEP))
    if np.allclose(top, bottom):
        angles = angles[1:]
    # An accepted cell may be off by the strain and by half an angle step.
    tolerance = length * (math.expm1(strain) + math.radians(0.5 * ANGLE_STEP))
    start = time.perf_counter()
    found = CoincidenceAlgorithm(layer(bottom), layer(top)).run(
        Nmax=_reach(top, bottom, length), Nmin=0, angles=angles, tolerance=tolerance, no_idealize=True) or []
    seconds = time.perf_counter() - start
    return seconds, [(np.asarray(item.N)[:2, :2], np.asarray(item.M)[:2, :2]) for item in found]


def run_supercell_core(top, bottom, length, strain):
    import supercell_core as sc

    def layer(cell):
        made = sc.lattice()
        made.set_vectors([*cell[0], 0.0], [*cell[1], 0.0], [0.0, 0.0, 20.0])
        made.add_atom("C", (0, 0, 0))
        return made

    angles = np.radians(np.arange(0.0, scan_range(top, bottom) + 0.5 * ANGLE_STEP, ANGLE_STEP))
    stack = sc.heterostructure().set_substrate(layer(bottom)).add_layer(layer(top))
    reach = _reach(top, bottom, length)
    start = time.perf_counter()
    result = stack.opt(max_el=reach, thetas=[angles], log=True)
    seconds = time.perf_counter() - start
    pairs = []
    for _, row in result.log.iterrows():
        # The log gives the bottom supercell; the top one is the nearest integer
        # matrix in the rotated top lattice.  Columns are lattice vectors here.
        m = np.array([[row["M_11"], row["M_12"]], [row["M_21"], row["M_22"]]], dtype=float)
        c, s = math.cos(row["theta_0"]), math.sin(row["theta_0"])
        turned = np.array([[c, -s], [s, c]]) @ top.T
        pairs.append((np.rint(np.linalg.solve(turned, bottom.T @ m)).T, np.rint(m).T))
    return seconds, pairs


def run_mlm(top, bottom, length, strain):
    sys.path.insert(0, str(Path(os.environ["MLM_HOME"]) / "src"))
    from MLM.fastscan import run_and_filter

    reach = _reach(top, bottom, length)
    hexagonal = rotation_order(top) == rotation_order(bottom) == 6
    start_angle = ANGLE_STEP if np.allclose(top, bottom) else 0.0
    # The settings its own strained search makes: a tolerance that grows with the
    # vector, a quarter wider than strain and half an angle step need, and the 200
    # shortest matches per angle.  Axis points are added, or it would miss cells.
    start = time.perf_counter()
    found = run_and_filter(
        *bottom, *top, start_angle, scan_range(top, bottom) + 0.5 * ANGLE_STEP, ANGLE_STEP, 5e-4, -reach, reach + 1,
        (60.0, 120.0) if hexagonal else (90.0,), include_axes=True, max_per_angle=200,
        relative_tol=1.25 * (strain + 0.5 * math.radians(ANGLE_STEP)))
    seconds = time.perf_counter() - start
    return seconds, [([[row["m1"], row["m2"]] for row in pair[:2]], [[row["n1"], row["n2"]] for row in pair[:2]])
                     for block in found for pair in block["results"]]


def twister_input(top, bottom, length, strain) -> str:
    """The input file ``get_ang.inp``: every key Twister reads, for one search."""

    reach = _reach(top, bottom, length)
    start = ANGLE_STEP if np.allclose(top, bottom) else 0.0
    stop = scan_range(top, bottom) + 0.5 * ANGLE_STEP
    mismatch = length * (math.expm1(strain) + math.radians(0.5 * ANGLE_STEP))
    shape = 60 if rotation_order(top) == rotation_order(bottom) == 6 else 90
    lines = ["range_nm:", f"{-reach} {reach + 1}", ""]
    for name, letter, cell in (("a", "a", bottom), ("b", "b", top)):  # its layer b is the one turned
        first, second = np.linalg.norm(cell, axis=1)
        lines += [f"celldm_{name}:", f"{first!r} {second!r} 25.0".replace("np.float64(", "").replace(")", ""), ""]
        rows = (cell[0] / first, cell[1] / second)
        for index, row in enumerate(rows, 1):
            lines += [f"{letter}{index}:", f"{row[0]:.15f} {row[1]:.15f} 0.0", ""]
        lines += [f"{letter}3:", "0.0 0.0 1.0", "", f"Number_basis_atoms_{name}:", "1", ""]
    lines += ["theta_range:", f"{start} {stop} {ANGLE_STEP}", "",
              "initial_mismatch_threshold (Angstrom):", f"{mismatch:.9f}", "",
              "final_mismatch_threshold (Angstrom):", "0.00001", "",
              "strain_per:", f"{100 * max(math.expm1(strain), 0.003):.6f}", "",
              "strain_tensor_vector:", "'True'", "", "strain_layer:", "'Top'", "",
              "DeepSearch:", "'False'", "", "fix_ang:", "'True'", "", "f_ang:", str(shape), "",
              "plot:", "'False'", ""]
    return "\n".join(lines)


def read_twister(folder: Path):
    """Integer matrices (top, bottom) from the files ``solutions/Angle_*.out``."""

    pairs = []
    for path in sorted((folder / "solutions").glob("Angle_*.out")):
        lines = path.read_text(encoding="utf-8").splitlines()
        blocks = [np.array([lines[i + k].split() for k in (1, 2)], dtype=float)
                  for i, line in enumerate(lines) if line.startswith("Superlattice")]
        pairs += [(np.rint(m), np.rint(n)) for n, m in zip(blocks[0::2], blocks[1::2])]
    return pairs


def run_twister(top, bottom, length, strain):
    script = Path(os.environ["TWISTER_HOME"]) / "SRC" / "get_angle.py"
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "get_ang.inp").write_text(twister_input(top, bottom, length, strain), encoding="utf-8")
        start = time.perf_counter()
        done = subprocess.run([os.environ.get("TWISTER_PYTHON", sys.executable), str(script)], cwd=folder,
                              env={**os.environ, "MPLBACKEND": "Agg"}, capture_output=True, text=True)
        seconds = time.perf_counter() - start
        if done.returncode:
            raise RuntimeError((done.stderr.strip().splitlines() or ["Twister failed"])[-1])
        return seconds, read_twister(Path(folder))


def read_cellmatch(path: Path):
    """Integer matrices (top, bottom) from CellMatch's ``results.dat``.

    ``indices1`` describes the first supercell vector and ``indices2`` the second;
    each gives two coefficients in the first layer, then two in the second.
    """

    pairs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split("|")
        if len(fields) >= 7 and fields[1].strip().isdigit():
            vectors = np.array([fields[5].split(), fields[6].split()], dtype=float)
            pairs.append((vectors[:, :2], vectors[:, 2:]))
    return pairs


def run_cellmatch(top, bottom, length, strain):
    script = Path(os.environ["CELLMATCH_HOME"]) / "match_cells.py"
    first = ANGLE_STEP if np.allclose(top, bottom) else 0.0
    angles = np.arange(first, scan_range(top, bottom) + 0.5 * ANGLE_STEP, ANGLE_STEP)
    # Its tolerance is the mismatch over the summed lengths of the two vectors.
    tolerance = 0.5 * (math.expm1(strain) + math.radians(0.5 * ANGLE_STEP))
    pairs, seconds = [], 0.0
    with tempfile.TemporaryDirectory() as folder:
        for name, cell in (("TOP", top), ("BOTTOM", bottom)):
            rows = "\n".join(f"{x:.15f} {y:.15f} 0.0" for x, y in cell)
            Path(folder, name).write_text(f"{name}\n1.0\n{rows}\n0.0 0.0 20.0\nC\n1\nDirect\n0.0 0.0 0.5\n",
                                          encoding="utf-8")
        for angle in angles:
            start = time.perf_counter()
            done = subprocess.run(
                [os.environ.get("CELLMATCH_PYTHON", "python2"), str(script), "TOP", "BOTTOM", "--rotate", f"{angle:.6f}",
                 "--nindex", str(_reach(top, bottom, length)), "--tolerance", f"{tolerance:.9f}",
                 "--unique", "0", "--show_progress", "0"],
                cwd=folder, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            seconds += time.perf_counter() - start
            if done.returncode:
                raise RuntimeError((done.stderr.strip().splitlines() or ["CellMatch failed"])[-1])
            pairs += read_cellmatch(Path(folder, "results.dat"))
    return seconds, pairs


RUNNERS = {"CELLSTINE": run_cellstine, "CELLSTINE --symmetric": partial(run_cellstine, symmetric=True),
           "CELLSTINE, 500 cells": partial(run_cellstine, count=500), "pymatgen": run_pymatgen, "hetbuilder": run_hetbuilder,
           "supercell-core": run_supercell_core, "MLM": run_mlm, "Twister": run_twister, "CellMatch": run_cellmatch}


def _worker(code: str, pair: str, length: float, output: str) -> None:
    top_name, bottom_name, _, strain = PAIRS[pair]
    top, bottom = LAYERS[top_name], LAYERS[bottom_name]
    if code.startswith("CELLSTINE"):  # first call pays for imports; report the steady time
        run_cellstine(top, bottom, 0.5 * length, strain)
    times = []
    for _ in range(3):
        seconds, pairs = RUNNERS[code](top, bottom, length, strain)
        times.append(seconds)
        if sum(times) > 10.0:
            break
    # Judged by the caller, so that judging never counts against the time limit.
    matrices = [[np.asarray(m, dtype=int).tolist(), np.asarray(n, dtype=int).tolist()] for m, n in pairs]
    Path(output).write_text(json.dumps({"seconds": min(times), "matrices": matrices}), encoding="utf-8")


def _launch(code: str, pair: str, limit: float, length: float | None = None):
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "result.json"
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", code, pair,
                   repr(length or PAIRS[pair][2]), str(output)]
        done = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, cwd=folder,
                                start_new_session=os.name == "posix")
        try:
            _, errors = done.communicate(timeout=limit)
        except subprocess.TimeoutExpired:
            if os.name == "posix":  # the code may have started a program of its own
                os.killpg(done.pid, signal.SIGKILL)
            else:
                done.kill()
            done.communicate()
            return {"status": f"stopped after {limit:g} s"}
        if done.returncode or not output.exists():
            return {"status": (errors.strip().splitlines() or ["failed"])[-1][:160]}
        saved = json.loads(output.read_text(encoding="utf-8"))
    top_name, bottom_name, usual, strain = PAIRS[pair]
    keys = distinct(LAYERS[top_name], LAYERS[bottom_name], saved["matrices"], length or usual, strain)
    return {"status": "ok", "seconds": saved["seconds"], "returned": len(saved["matrices"]), "keys": sorted(keys)}


def report(pair: str, rows: dict, length: float | None = None) -> dict:
    """Print one pair: time, time over CELLSTINE's, and cells found out of all found by anyone."""

    brief: dict = {"cells": 0, "codes": {}}

    found = {code: {tuple(key) for key in rows[code].get("keys", [])} for code in RUNNERS if code in rows}
    if PAIRS[pair][0] == PAIRS[pair][1]:  # the untwisted 1x1 cell is not a moire cell
        found = {code: {key for key in keys if key[:2] != (1, 1)} for code, keys in found.items()}
    union: set = set()
    for keys in found.values():
        union |= {key for key in keys if not same(key, union)}
    length, strain = length or PAIRS[pair][2], PAIRS[pair][3]
    print(f"\n{pair}: moire vectors up to {length:g} Ang, strain up to {100 * strain:g}%, "
          f"{len(union)} distinct cells in all")
    brief["cells"] = len(union)
    ours = rows.get("CELLSTINE", {}).get("seconds")
    for code in found:
        row = rows[code]
        brief["codes"][code] = {"status": row["status"]}
        if row["status"] != "ok":
            print(f"  {code:15s} {row['status']}")
            continue
        covered = sum(same(key, found[code]) for key in union)
        brief["codes"][code].update(seconds=round(row["seconds"], 4), found=covered)
        ratio = f"{row['seconds'] / ours:9.1f}x" if ours and code != "CELLSTINE" else " " * 10
        print(f"  {code:15s} {row['seconds']:10.3f} s {ratio}   finds {covered} of {len(union)}")
    sys.stdout.flush()
    return brief


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=float, default=300.0, help="seconds allowed for one code on one pair")
    parser.add_argument("--pairs", nargs="*", default=list(PAIRS), help="names of the pairs to run")
    parser.add_argument("--codes", nargs="*", default=list(CODES), help="names of the codes to run")
    parser.add_argument("--json", default=None, help="also write the results to this file")
    parser.add_argument("--lengths", nargs="*", type=float, default=None,
                        help="repeat each pair for these longest vectors; a code stops at its first failure")
    parser.add_argument("--merge", nargs="*", default=None, help="report the results saved in these files instead of running")
    parser.add_argument("--summary", default=None, help="write times and counts, without the cells, to this file")
    parser.add_argument("--worker", nargs=4, default=None, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.worker:
        code, pair, length, output = options.worker
        _worker(code, pair, float(length), output)
        return 0
    table = {}
    if options.merge:
        brief = {}
        for name in options.merge:
            for pair, rows in json.loads(Path(name).read_text(encoding="utf-8")).items():
                table.setdefault(pair, {}).update(rows)
        for label, rows in table.items():
            pair, _, length = label.partition(" @ ")
            brief[label] = report(pair, rows, float(length) if length else None)
        if options.summary:
            Path(options.summary).write_text(json.dumps(brief, indent=1) + "\n", encoding="utf-8")
    elif options.lengths:
        for pair in options.pairs:
            running = list(options.codes)
            for length in sorted(options.lengths):
                rows = {code: _launch(code, pair, options.limit, length) for code in running}
                table[f"{pair} @ {length:g}"] = rows
                report(pair, rows, length)
                running = [code for code in running if rows[code]["status"] == "ok"]
                if options.json:
                    Path(options.json).write_text(json.dumps(table), encoding="utf-8")
    else:
        for pair in options.pairs:
            table[pair] = {code: _launch(code, pair, options.limit) for code in options.codes}
            report(pair, table[pair])
            if options.json:
                Path(options.json).write_text(json.dumps(table), encoding="utf-8")
    if options.json:
        Path(options.json).write_text(json.dumps(table), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
