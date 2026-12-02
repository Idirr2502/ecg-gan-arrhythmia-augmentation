# Journal

How this public repository was prepared from my thesis code. Newest entries first.

## 2026-12-02 — README vs thesis check
- Independent read-only check of both READMEs against the full thesis text: numbers in Tab. 4.1, 4.2, 4.5–4.9, timings, filters, split and conclusions match; EN and PL agree. Fixed: WGAN-GP data setup now follows the thesis (inter-patient split, sec. 2.2.3) and notes that the preserved V5 script reads the all-records normal-beat set. Kept: second lead V1 (MIT-BIH documentation; the thesis says V5).

## 2026-12-02 — Conclusions and further work
- README (EN+PL): new section with the thesis conclusions and directions for further work (thesis section 4.5). Conclusion 3 (Hybrid gain) carries a pointer to Limitations, because the pre-publication re-check showed the gain is not consistent across generators.

## 2026-12-02 — Polish README rewritten in thesis terminology
- README.pl.md rewritten as natural Polish instead of a literal translation, using the terms of the thesis: "pobudzenie" (not "uderzenie"), "rekord", "RR", "Hybryda", "F1 makro", "pomocnicza głowica klasyfikująca", "sygnatura modelu generatywnego", "zapadanie indukowane warunkowaniem", "stosunek retencji". Content, numbers and structure unchanged (numbers checked mechanically against the previous version).

## 2026-12-02 — Thesis availability
- README (EN+PL): removed the offer to share the thesis on request; the thesis stays unpublished and this repo presents a selected part. LinkedIn kept as a contact link.

## 2026-12-01 — Release checks and fixes
- Smoke-tested every model in the documented environment (built and run for one training step on random data): TimeGAN, WGAN-GP V5, cGAN V7 and the TSTR classifier. The thesis code needs the legacy Keras 2 API (`tf-keras` + `TF_USE_LEGACY_KERAS=1`); under Keras 3, TimeGAN's optimizers and the TSTR data generator fail. The WGAN-GP and cGAN training steps use XLA and are meant for a GPU (on a CPU the first step compiles for tens of minutes).
- Removed `fastdtw` from the dependencies: with SciPy 1.15 its distance call fails, and `cgan/metryki.py` falls back to its own DTW implementation.
- `download_mitdb.py` now checks that all 48 records are complete.
- README: added the limitations found while re-checking the code and data (R-R measured between annotations including non-beat markers: 4.21 % of beats; MMD² bandwidth chosen per term; early-stopping validation sampled after augmentation; no rebalancing-only control for the Hybrid result), a map of the result folders, and a note on the published warm-up schedule.
- Fixed leftover texts in the code (one untranslated comment, misleading messages, a channel label).

## 2026-12-01 — README and results
- Copied the original logs (TSTR runs of V6, V7 with auxiliary-classifier weights 0, 1, 2; dataset build; two-sample CNN test) and the distribution-metrics CSV to `results/`, and 7 original plots to `figures/`.
- Wrote the README (English) and its Polish version: the research story in five decisions, results, limitations, how to run. Every number was checked against the thesis and the logs.

## 2026-12-01 — Model scripts imported and cleaned up
- TimeGAN: the git history starts from the unchanged upstream implementation (`mcps5601/TimeGAN-tensorflow2`, MIT), then my earliest preserved iteration (2025-12-30: 2048 samples, single channel), then the final thesis version. Intermediate iterations were never version-controlled.
- `wgan_gp/` and `cgan/`: original scripts imported first, then cleaned up (comments and messages in English, paths, UTF-8). The logic of every function was compared with the originals using an AST check (identical).

## 2026-12-01 — Data preparation verified on MIT-BIH
- Original data scripts imported, then cleaned up the same way; added `download_mitdb.py`.
- Rebuilt the datasets on a CPU (~3 min): the class counts match the original thesis log exactly (test 48,877 beats; training 56,472 raw, 28,094 after capping and augmentation), and `rr_stats.npz` is bit-identical. Patient check: class L comes from records 109 and 207 in training and from 111 and 214 in testing.
- `dataset_new.py` (normal beats for TimeGAN/WGAN-GP) sets no random seed, so its 15,000-segment subset is not bit-reproducible.

## 2026-12-01 — Repository skeleton
- uv project (TensorFlow 2.16.1 as in the thesis), a compile check of all scripts, MIT licence.
