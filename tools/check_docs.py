"""Run the commands in the user documentation and check its links.

    python tools/check_docs.py

Every ``cellstine ...`` line of a ``bash`` block is executed, page by page, in a
scratch folder holding a copy of ``input/examples``.  ``<run-id>`` stands for
the newest run of that workflow.  Lines with an upper-case placeholder file, such
as ``START.vasp``, are only checked against the parser.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = [
    ROOT / "README.md",
    ROOT / "USAGE_GUIDE.md",
    ROOT / "docs" / "quickstart.md",
    ROOT / "docs" / "conventions.md",
    ROOT / "docs" / "cli.md",
    ROOT / "docs" / "moire-performance.md",
    *sorted((ROOT / "docs" / "workflows").glob("*.md")),
]
LINKED = [*PAGES, ROOT / "AGENTS.md", ROOT / "docs" / "README.md", ROOT / "docs" / "verification.md", *sorted((ROOT / "docs").glob("release-notes-*.md")), ROOT / "CHANGELOG.md",
          ROOT / "docs" / "development" / "README.md"]
BLOB = "https://github.com/sarwin89/cellstine/blob/main/"
PLACEHOLDER = re.compile(r"\b[A-Z][A-Z_]{2,}\.vasp\b")


def commands(page: Path) -> list[str]:
    text = page.read_text(encoding="utf-8")
    lines: list[str] = []
    for block in re.findall(r"```bash\n(.*?)```", text, flags=re.S):
        lines += [line.strip() for line in block.splitlines() if re.match(r"\s*cellstine \S+ [^<]", line + " x")]
    return lines


def run_page(page: Path) -> list[str]:
    problems: list[str] = []
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        shutil.copytree(ROOT / "input" / "examples", work / "input" / "examples")
        for line in commands(page):
            words = shlex.split(line)[1:]
            if "--help" in words or words == ["--version"] or len(words) < 2:
                continue
            if PLACEHOLDER.search(line):
                check = "import sys; from cellstine.cli.parsers import build_parser; build_parser().parse_args(sys.argv[1:])"
                result = subprocess.run([sys.executable, "-c", check, *words], cwd=work, env=env, capture_output=True, text=True, encoding="utf-8")
            else:
                for position, word in enumerate(words):
                    if "<run-id>" in word:
                        parent, name = word.split("<run-id>")
                        runs = [path for path in (work / parent).glob("*") if (path / name.strip("/")).exists()]
                        if words[0] == "moire":  # continue from a search, not from a build
                            runs = [path for path in runs if list(path.glob("results.*"))]
                        if not runs:
                            problems.append(f"{page.name}: no earlier run provides {word}")
                            break
                        newest = max(runs, key=lambda path: path.stat().st_mtime_ns)
                        words[position] = str(newest / name.strip("/"))
                result = subprocess.run([sys.executable, "-m", "cellstine", "--plain", *words], cwd=work, env=env, capture_output=True, text=True, encoding="utf-8")
            if result.returncode:
                tail = (result.stderr or result.stdout).strip().splitlines()[-1:]
                problems.append(f"{page.name}: {line}\n    {tail}")
    return problems


def links(page: Path) -> list[str]:
    problems = []
    for target in re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8")):
        path = target.split("#")[0]
        if path.startswith(BLOB):
            exists = (ROOT / path[len(BLOB):]).exists()
        elif not path or "://" in path:
            continue
        else:
            exists = (page.parent / path).exists()
        if not exists:
            problems.append(f"{page.relative_to(ROOT)}: broken link {target}")
    return problems


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    problems = [problem for page in LINKED for problem in links(page)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for found in pool.map(run_page, PAGES):
            problems += found
    print("\n".join(problems) or f"{sum(len(commands(page)) for page in PAGES)} documented commands and all links are good")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
