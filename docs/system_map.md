# System map

Status: skeleton only. Thesis scripts are added step by step (see `docs/plans/2026-11-20-repo-variant-b.md`).

## Planned layout and data flow

```
data_preparation/  MIT-BIH (PhysioNet) → filtered, R-centred 256-sample beats (+ R-R rhythm vector)
        │            → data/processed/*.tfrecord
        ├──► timegan/   Experiment A: adapted TimeGAN (recurrent)
        ├──► wgan_gp/   Experiment B: unconditional WGAN-GP V5 on normal beats + diagnostics
        └──► cgan/      Target model: conditional GAN V7 (8 classes) → TSTR/TRTR/hybrid evaluation
results/   original logs/CSVs from thesis runs (untouched)
figures/   selected plots from thesis runs
tests/     compile check of every script
```

All scripts are run from the repository root (`uv run python <folder>/<script>.py`).
