# Journal

Newest entries first.

## 2026-12-01 — Step 1: project skeleton
- What: renamed the repo to `ecg-gan-arrhythmia-augmentation`, dropped the earlier `ecggan` package skeleton (plan v1), made it a non-package uv project, added a compile-only test, set the git author (GitHub no-reply address) and the MIT licence holder.
- Why: plan v3 is cleanup-only. Thesis code stays authentic, so there is nothing to package; the compile test guards against syntax errors introduced during cleanup.
- Files: `pyproject.toml`, `tests/test_compile.py`, `.gitignore`, `LICENSE`, `docs/*`.
