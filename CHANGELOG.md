# Changelog

## [Unreleased]

### Added
- Browser workbench (`ui/server.py`, `ui/index.html`) that runs `DriftTracker.compare()` on the demo batches or pasted CSVs.

### Fixed
- PSI and Jensen-Shannon on low-cardinality numeric columns (0/1 flags, 1-5 ratings) merged values into one bin and could report zero drift. Each distinct value now gets its own bin when there are no more than `n_bins` of them.
- The workbench now shows the prediction drift section instead of leaving it in the raw JSON.
- An infinite value in the reference no longer becomes the allowed range or produces invalid JSON.

## [0.2.0] - 2026-12-28

### Added
- PEP 621 `pyproject.toml` with single-line upper-bounded dependencies and committed `uv.lock`.
- Multi-job CI running Ruff lint/format, Mypy, Bandit SAST, `pip-audit`, and coverage gate across Python 3.11 & 3.12.
- Dependabot config, tag-triggered release workflow, `py.typed`, `.editorconfig`, `CONTRIBUTING.md`, and `SECURITY.md`.
