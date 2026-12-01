# Journal

Newest entries first.

## 2026-12-01 — Steps 10–11: README review, Polish version, final checks
- An independent review (fresh model, with the thesis PDF and logs) found factual imprecisions in the README draft: 73 % N attributed to the training set (it is the test set), an unsupported explanation of the 5-class AAMI result, 99 % detectability generalized to V7 (it was measured only for the unconditional WGAN-GP), the second MIT-BIH lead (mostly V1, not V5). All fixed. Added limitations agreed with Jakub: Hybrid gain also present in V6 (not specific to V7), single runs (TRTR noise 0.346–0.373), λ_ac chosen on test patients; new section "What I would do differently". Transitional conditioning is described as in the thesis; a note says the scripts are the last preserved versions.
- README.pl.md created (full Polish version). Readability: ECG glossary, version map, plain-language framing of FiLM/AC-GAN, TimeGAN debugging details collapsed.
- Final check: clean clone → `uv sync` → `pytest` 24/24; no private paths or tooling files tracked; all commits by Jakub Kojło with the GitHub no-reply address.

## 2026-12-01 — Steps 5–9: TimeGAN history, model scripts cleaned, results, README draft
- TimeGAN: git history upstream `mcps5601/TimeGAN-tensorflow2` (unchanged) → iteration 0 snapshot from 2025-12-30 (2048 samples, 1 channel; recovered from a private repo) → final thesis version → cleanup. Only the files used by `train_timegan.py` are included; the upstream MIT licence is kept.
- wgan_gp/ (4 scripts) and cgan/ (3 scripts): originals imported, then cleaned up (English comments/messages, paths, UTF-8/LF; A100 ptxas workaround kept with an English comment). The logic check now compares only the interpolated expressions of f-strings (a reworded message changed the f-string structure → false positive); all 22 files pass, and a mutation inside an f-string expression is still caught.
- results/: original TSTR logs (V6, λ_ac = 0, 2, V7), dataset log, two-sample CNN log/CSV, distribution metrics CSV. figures/: 7 original plots (Polish titles). `cnn_eval.png` was dropped because it comes from an earlier classifier run (99.9 %) and would contradict the unified V2–V5 test (99.65 % for V5).
- README.md (EN) draft: TL;DR, glossary, research story (5 decisions), results, limitations, how to run, credits. Every number was checked against the thesis or `results/`.

## 2026-12-01 — Steps 3–4: data preparation cleaned and verified on MIT-BIH
- What: imported the original data scripts (commit `fd48b2a`), then cleaned them up: English comments/messages, paths under `data/`, dead example code removed from `utilities/filters.py`. Added `download_mitdb.py` (creates `data/` and `outputs/`). Pinned `pandas<3` (wfdb 4.3.0 breaks on pandas 3).
- Verification: the AST logic check passes for all 5 scripts. Rebuilding on CPU (~3 min) gives exactly the class counts of the original thesis log: test 48,877 (N 35,743 / L 4,123 / R 1,650 / A 1,735 / V 3,381 / F 388 / / 1,541 / f 316), train RAW 56,472, train FINAL 28,094. `rr_stats.npz` is bit-identical to the original, so the seeded augmentation reproduces too. Patient split: class L train 3,949 (records 109, 207) vs test 4,126 (111, 214), disjoint (thesis Tab. 4.9). Normal-beat set: 15,000 segments, NeuroKit2 finds an R peak in 99.95 %.
- Note: `dataset_new.py` sets no random seed, so the normal-beat subset is not bit-reproducible (the count is).

## 2026-12-01 — Step 1: project skeleton
- What: renamed the repo to `ecg-gan-arrhythmia-augmentation`, dropped the earlier `ecggan` package skeleton (plan v1), made it a non-package uv project, added a compile-only test, set the git author (GitHub no-reply address) and the MIT licence holder.
- Why: plan v3 is cleanup-only. Thesis code stays authentic, so there is nothing to package; the compile test guards against syntax errors introduced during cleanup.
- Files: `pyproject.toml`, `tests/test_compile.py`, `.gitignore`, `LICENSE`, `docs/*`.
