# Release checklist

CELLSTINE releases are cut from `main`. Use `dev` for integration work, then
fast-forward `main` only after the release candidate passes the gates below.

## Versioning

- Use semantic versions.
- Use a major release for hard CLI/API breaks, such as the Gram-form moire
  replacement and simplified CLI in the 3.x line.
- Do not move a pushed release tag silently. If a blocker is found after a tag
  has been pushed, prefer a patch release unless the tag was clearly never
  consumed and the maintainer explicitly decides to replace it.

## Required gates

Run these before publishing package artifacts:

```powershell
python -m pytest tests -q
python tools/review_inventory.py --check
python -m build --sdist --wheel
python -m twine check dist/*
```

Then smoke-test both artifacts in clean environments:

```powershell
python -m venv .release-core-venv
.release-core-venv\Scripts\python.exe -m pip install dist\cellstine-<version>-py3-none-any.whl
.release-core-venv\Scripts\cellstine.exe --version

python -m venv .release-cli-venv
.release-cli-venv\Scripts\python.exe -m pip install "dist\cellstine-<version>-py3-none-any.whl[cli]"
.release-cli-venv\Scripts\cellstine.exe --help

python -m venv .release-sdist-venv
.release-sdist-venv\Scripts\python.exe -m pip install dist\cellstine-<version>.tar.gz
.release-sdist-venv\Scripts\cellstine.exe --version
```

For supported Python versions, run the full test suite on Python 3.10 through
3.14. The GitHub Actions workflow mirrors that matrix on Windows because
the guided CLI has Windows console-encoding behavior that should remain tested.
Check that the candidate also passes the minimum NumPy job, the nine portable
workflow jobs across Windows, Linux and macOS, and the package build job.

The Python 3.12 CI job also records line/branch test coverage and retains
`coverage.xml` as the `python-3.12-coverage` workflow artifact. Review progress
is tracked separately in [optimization/README.md](optimization/README.md):
coverage percentages do not prove that a function has been reviewed.

## Publishing

Publishing a GitHub release runs `.github/workflows/publish.yml`. It builds the package,
checks that the tag matches the version, installs and runs both files, and uploads them to
PyPI. PyPI trusts that workflow directly (trusted publishing: owner `sarwin89`, repository
`cellstine`, workflow `publish.yml`, environment `pypi`), so there is no token to store.
A version on PyPI can never be replaced, only yanked. Publish only when the maintainer asks.

[publication-plan.md](publication-plan.md) is the earlier planning record.

Before selecting a candidate, review the
[release preparation audit](optimization/release-preparation-audit.md) for
known limitations and the migration from JSON to NPZ as the default moiré
results format. Keep the release version consistent in `pyproject.toml`,
`src/cellstine/__init__.py`, and the README badge. Follow the publication
plan for artifact provenance, publication and post-publication verification.

`dist/`, local release virtual environments, pytest basetemps, and Python cache
directories are generated local artifacts and should not be committed.
