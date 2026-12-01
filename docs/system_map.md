# System map

Original master's thesis code (cleaned up, logic unchanged). All scripts are run from the repository root (`uv run python <folder>/<script>.py`); they read and write relative paths under `data/` and `outputs/`.

## Data flow

```
PhysioNet MIT-BIH ──download_mitdb.py──► data/mitdb/ (48 records, 2 leads, 360 Hz)
        │
        ├─ dataset_cgan_vect.py ─► data/processed/cgan_vect_datasets/{train,test}.tfrecord + rr_stats.npz
        │     8 classes, 256-sample R-centred beats + raw R-R vector (pre, post, local median) in seconds,
        │     inter-patient split (24 train / 22 test records, record 102: class f → test),
        │     train capped (N, / ≤ 5000) and augmented (A×3, F×5, f×3; shift ±3 samples, scale 0.95–1.05)
        │     → train 28,094 / test 48,877 beats (seed 42, reproduces the thesis exactly)
        │
        └─ dataset_new.py ───────► data/processed/ekg_centered_256_N_only.tfrecord
              normal beats ('N', '.') from all 48 records, 15,000 segments (no seed)

ekg_centered_256_N_only ─► timegan/train_timegan.py ─► outputs/tensorboard/<run>/ (checkpoints, previews)
                        ─► wgan_gp/wgan-gp-V5-self-attention.py ─► outputs/checkpoints_wgangp_v5/
                        ─► wgan_gp/{cnn_dyskryminator_wgan_V25, spectral_diagnostics, peaks_detection}.py
                              (two-sample CNN test over V2–V5, spectrum/autocorrelation plots, NeuroKit2 waves;
                               they expect generator weights in outputs/checkpoints_wgangp_v*)

cgan_vect_datasets ─► cgan/cgan_vect_v7_tuned.py ─► outputs/checkpoints_cgan_v7tun_vect/gen_final.weights.h5
                   ─► cgan/tstr_evaluation_v7_vect_tuned.py ─► outputs/tstr_evaluation_v7tun_vect/ (TSTR/TRTR/Hybrid, 8 + 5 classes)
                   ─► cgan/metryki.py ─► outputs/metryki_dystrybucyjne_per_klasa.csv (MMD², Fréchet, DTW)
```

R-R features are stored raw (seconds) and z-scored with `rr_stats.npz` when loaded by the cGAN and the evaluation scripts. They are measured between consecutive annotations of the MIT-BIH `.atr` file, including non-beat markers.

## Runtime notes

- Run everything with `TF_USE_LEGACY_KERAS=1` (TensorFlow 2.16 + `tf-keras`): the thesis code uses the Keras 2 API (TimeGAN legacy optimizers and `.h5` checkpoints, `Sequence` with list inputs in the TSTR classifier).
- WGAN-GP V5 and cGAN V7 training steps are compiled with XLA (`jit_compile=True`): GPU expected.
- `spectral_diagnostics.py` and `peaks_detection.py` load the V4 generator (architecture without attention); `cnn_dyskryminator_wgan_V25.py` loads V2–V5 and skips missing checkpoints. Only V5 can be trained from this repository.
- `metryki.py` uses its own DTW implementation when `fastdtw` is not installed (it is not a dependency).

## Modules

| Path | Role |
|---|---|
| `data_preparation/download_mitdb.py` | Downloads MIT-BIH, creates `data/` and `outputs/` (added for the public repo). |
| `data_preparation/dataset_cgan_vect.py` | Builds the conditional 8-class dataset with R-R features. |
| `data_preparation/dataset_new.py` | Builds the normal-beat dataset for the unconditional models. |
| `data_preparation/validate_dataset.py` | NeuroKit2 check that every normal-beat segment has an R peak at sample ~100. |
| `data_preparation/verify_patient_split.py` | Counts L/R beats per record in train vs test (thesis Tab. 4.9). |
| `data_preparation/utilities/filters.py` | Butterworth band-pass/band-stop (zero-phase) and other filters. |
| `timegan/train_timegan.py` | Training entry point for Experiment A. |
| `timegan/TimeGAN_tensorflow2/hider/timegan/` | Adapted TimeGAN (upstream mcps5601, MIT): `timegan.py` + embedder/recovery/generator/supervisor/discriminator. |
| `wgan_gp/wgan-gp-V5-self-attention.py` | Unconditional WGAN-GP V5 (self-attention + feature matching). |
| `wgan_gp/cnn_dyskryminator_wgan_V25.py` | Two-sample CNN test, real vs synthetic, for V2–V5. |
| `wgan_gp/spectral_diagnostics.py` | Spectrum, spectrum difference, autocorrelation, per-sample distribution plots. |
| `wgan_gp/peaks_detection.py` | NeuroKit2 R-peak detection and P/Q/S/T delineation rates, real vs synthetic. |
| `cgan/cgan_vect_v7_tuned.py` | Final conditional GAN V7 (FiLM, auxiliary classifier, transitional conditioning, R-R head). |
| `cgan/tstr_evaluation_v7_vect_tuned.py` | Two-stream CNN classifier; TSTR/TRTR/Hybrid at 8 and 5 (AAMI) classes. |
| `cgan/metryki.py` | Per-class distribution metrics (MMD², Fréchet distance, DTW). |
| `results/`, `figures/` | Original thesis outputs (untouched, Polish messages/titles). |
| `tests/test_compile.py` | Compiles every script (guards the cleanup against syntax errors). |
