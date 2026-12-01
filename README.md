# Synthetic ECG heartbeats with GANs for rare-arrhythmia augmentation

**English** | [Polski](README.pl.md)

Code from my master's thesis: generative models that create realistic, single-heartbeat ECG signals on demand, with the goal of filling the gaps that rare arrhythmias leave in training data for heartbeat classifiers.

## TL;DR

- **Problem.** Heartbeat classifiers learn the common cases well and the rare ones badly, because rare arrhythmias are rare in the data. Real patient ECGs are also hard to collect and share. Can a model *generate* realistic beats of a chosen type to fill these gaps?
- **What I built.** A data pipeline on the public MIT-BIH Arrhythmia Database and three generative architectures, tried one after another: a recurrent TimeGAN, a convolutional WGAN-GP and, as the final model, a **conditional GAN that generates any of 8 beat types on request**.
- **Result.** A classifier trained **only on synthetic beats** recognizes right bundle branch block (class R) in real, previously unseen patients with **F1 = 0.85 (precision 0.99)**. The baseline conditional model scored **0.00** on this class, because it ignored the requested type. Adding synthetic beats to the real training data raises the 8-class macro F1 from **0.369 to 0.435**.
- **Equally important: the limits.** The gain disappears at the coarser 5-class level. One class (L) fails for every model, including one trained on real data. A deep classifier can still tell synthetic from real beats with about 99 % accuracy. The sections below explain why.

## Why this matters

ECG datasets are heavily imbalanced. In the test set used here, normal beats are 73 % of all beats, while two of the 8 classes (both fusion types) make up less than 1 % each. A model trained on such data is accurate "on average" and weak exactly where it matters: on the rare, clinically relevant beats. Synthetic data is one way to rebalance a dataset without collecting more patient recordings, which is slow, expensive and restricted by privacy rules.

The hard part is not *generating* something that looks like an ECG, but generating beats that are **useful**: they must carry the specific shape of their class, and that shape must transfer to patients the generator has never seen.

## Glossary (one line each)

- **GAN (Generative Adversarial Network)**: two networks trained against each other. A *generator* creates samples, and a *critic* (or *discriminator*) learns to tell them apart from real ones.
- **WGAN-GP**: a GAN variant with a more stable training signal (Wasserstein distance with a gradient penalty).
- **Conditional GAN (cGAN)**: a GAN that receives a label ("make a class-R beat") together with the random noise.
- **TSTR / TRTR / Hybrid**: three ways to train the same classifier, always **tested on real data from other patients**. TSTR = trained on synthetic beats only, TRTR = trained on real beats only (the reference), Hybrid = trained on real + synthetic.
- **Inter-patient split**: no patient appears in both the training and the test set. It is harder than a random split, but it is the only honest test of generalization to new patients.
- **Macro F1**: the F1 score averaged over classes with equal weight, so rare classes count as much as common ones.

## What is in this repository (and what is not)

| Included | Not included |
|---|---|
| Data preparation: MIT-BIH → filtered, R-peak-centred 256-sample beats + rhythm (R-R) features, inter-patient split | Trained model weights: they stayed on the university GPU cluster |
| Experiment A: my adaptation of TimeGAN (final iteration, git history from the original) | Intermediate experiments (WGAN-GP V1–V4, conditional V6, ablation variants) as separate files |
| Experiment B: unconditional WGAN-GP V5 + diagnostic tools | The full thesis text (available on request, see the end of this README) |
| Final model: conditional GAN V7 + TSTR/TRTR/Hybrid evaluation + distribution metrics | |
| Original logs, result tables and plots from the thesis runs (`results/`, `figures/`) | |

The code is the **original research code**, left as it was written. For this release I only cleaned it up: I translated comments and console messages to English, removed commented-out dead code, and changed file paths to a `data/` / `outputs/` layout. A small AST-based check confirmed that the logic of every function is unchanged. Plot titles and log messages in `results/` and `figures/` are the original outputs and are in Polish.

## Pipeline overview

```mermaid
flowchart LR
    A[MIT-BIH<br/>48 records, 2 leads, 360 Hz] --> B[Filtering<br/>1.2-120 Hz band-pass<br/>49-61 Hz band-stop]
    B --> C[Beat extraction<br/>256 samples ~0.71 s<br/>centred on the R peak<br/>+ R-R rhythm features]
    C --> D[Inter-patient split<br/>24 training / 22 test records]
    D --> E[Training set<br/>capped + augmented<br/>28,094 beats]
    D --> F[Test set<br/>untouched, real only<br/>48,877 beats]
    E --> G[Generative model<br/>TimeGAN / WGAN-GP / cGAN V7]
    G --> H[Synthetic beats<br/>5,000 per class]
    H --> I[Classifier: TSTR / Hybrid]
    E --> J[Classifier: TRTR]
    I --> K[Evaluation on real test patients]
    J --> K
    F --> K
```

The 8 beat classes follow MIT-BIH annotations: **N** normal, **L** left / **R** right bundle branch block, **A** atrial premature, **V** premature ventricular, **F** fusion of ventricular and normal, **/** paced, **f** fusion of paced and normal. Results are also reported on the 5 standard AAMI groups (N, S, V, F, Q).

## The research story: problem → hypothesis → experiment → decision

### 1. Recurrent TimeGAN: a dead end, and why

**Hypothesis.** An ECG is a time series, so a model built for time series (TimeGAN, recurrent GRU cells) should fit.

**What happened.** The first goal was a 5.6-second segment (2,048 samples). Even on an 80 GB A100 this was so memory-hungry that the batch size had to drop to 32 (typical GANs use 128–256), and one run of 20,000 iterations took 12.8 hours. The output was high-frequency noise: over thousands of steps the recurrent network "forgot" the sharp QRS complex (vanishing gradients). I shortened the window to 512 and then to 256 samples and diagnosed and fixed one failure after another:

- **"Checkerboard" artifacts.** Upsampling layers created periodic stair-steps, and a verification CNN rejected 99 % of the beats because of them. Fix: transposed convolutions with a kernel size divisible by the stride.
- **Blunted R peaks.** The output activation squeezed the peak values. Removing it exposed exploding gradients: the generator loss jumped from about 1–2 to more than 14 within about 100 iterations.
- **Unstable training.** Fixes: separate optimizers for the embedder, the generator and the discriminator (a slower one for the discriminator), gradient clipping, and skipping discriminator updates when it was already "winning".

**Result.** Between 2025-12-31 and 2026-04-28 I ran **31 training runs in 13 configurations**. The model sometimes briefly produced ECG-like signals, but did not reproduce them on retraining, and after about 32,000 iterations it always collapsed into rectangular oscillations.

**Decision.** I stopped this line. Cutting the window from 2,048 to 256 samples removed the very advantage that justified a recurrent model (long-range memory), and published evaluations of TimeGAN on physiological signals report the same problem. *In git:* `timegan/` starts from the unchanged original implementation, followed by my earliest preserved iteration (2048-sample, single-channel) and the final version. The intermediate iterations were never version-controlled. They are described in the thesis, and the run names survive in the cluster logs.

### 2. Convolutional WGAN-GP: the right shape, but a "fingerprint"

**New hypothesis.** A 256-sample beat is less a sequence than a **spatial pattern**: a sharp QRS complex on a flat background. Convolutions handle such patterns naturally. The generator upsamples with long kernels (15 samples), and the critic looks at the signal at three scales at once (kernels 5, 9, 15).

**Result on normal beats.** The morphology is right. NeuroKit2, a standard ECG analysis library, finds the characteristic waves as often in synthetic beats as in real ones:

| Wave | R | P | Q | S | T |
|---|---|---|---|---|---|
| Real beats | 100.0 % | 98.4 % | 93.9 % | 99.9 % | 85.6 % |
| Synthetic beats | 100.0 % | 99.6 % | 96.1 % | 100.0 % | 93.3 % |

The mean spectrum and the autocorrelation match the real data as well:

<p align="center"><img src="figures/wgan_gp/spectrum_ch0.png" width="80%" alt="Mean FFT spectrum, real vs synthetic"></p>

**But.** An independent CNN classifier still told synthetic from real beats almost perfectly. I added loss terms aimed at every statistical difference I could measure: DC offset, the 50 Hz notch band, segment edges (V3, V4). Then I added self-attention and feature matching (V5). The statistics moved closer to the real data, but the detectability barely changed:

| Version | Change | CNN real-vs-synthetic accuracy |
|---|---|---|
| V2 | baseline (spectral + boundary losses) | 99.80 % |
| V3 | tuned statistical loss terms | 99.60 % |
| V4 | + DC and notch-band losses | 98.95 % |
| V5 | + self-attention + feature matching | 99.65 % |

**Decision.** This is the known "GAN fingerprint" effect: generators leave multi-scale structural traces that simple statistics do not capture but a deep network does. More model capacity did not remove it. So I **changed the success criterion**: from "indistinguishable from real" to "**useful for the downstream task**", measured with TSTR.

### 3. Conditional GAN: the model ignored the requested class

**Problem.** The baseline conditional model (V6) received the class label only at its input. For classes whose shape differs only subtly from normal beats, it generated an averaged normal beat regardless of the label. A classifier trained on its output scored **F1 = 0.00 on class R**. The literature calls this collapse by conditioning.

**Fix (V7), three components:**

1. **FiLM modulation.** The label rescales and shifts the features in *every* generator block, instead of being fed in only once at the input, where its information got washed out.
2. **Auxiliary classifier head in the critic (AC-GAN).** The critic also predicts the class, and the generator is rewarded when its beat is recognizable as the requested class.
3. **Transitional conditioning.** The weight of the conditioning terms rises linearly from 0 to 1 over the first 15 epochs. The model first learns the general ECG shape from all data, then learns to separate the classes.

The generator also outputs the 3-number rhythm vector (R-R intervals: previous, next, local median) that belongs to the beat. The critic receives both the beat and its rhythm vector, and uses the class label through a projection discriminator.

<p align="center"><img src="figures/cgan_v7/samples_e150.png" width="70%" alt="Synthetic beats of all 8 classes generated by the final model"></p>
<p align="center"><em>Synthetic beats from the final model, three per class (rows: N, L, R, A, V, F, /, f; blue: lead MLII, orange: lead V5).</em></p>

### 4. Ablation: which component actually helped?

My hypothesis was that the auxiliary classifier would do most of the work. The ablation showed otherwise:

| Configuration | Class R: precision / recall / F1 (TSTR) | Macro F1, 8 classes (TSTR) | TSTR / TRTR ratio |
|---|---|---|---|
| V6 baseline | – / – / 0.000 | 0.286 | 0.77 |
| V7, auxiliary classifier off (FiLM only) | 0.356 / 0.767 / 0.486 | 0.390 | 1.13 |
| **V7, auxiliary classifier weight 1 (final)** | **0.989 / 0.745 / 0.850** | **0.445** | **1.20** |
| V7, auxiliary classifier weight 2 | 0.819 / 0.231 / 0.360 | 0.358 | 0.98 |

- **FiLM alone** brought class R back from 0 to 0.49. Carrying the label to every resolution level was the key fix.
- **The auxiliary classifier** works as a precision/recall dial. Moderate weight gives the best result, while too much weight makes the generator less diverse and recall collapses.

### 5. Class L: a data limit, not a model limit

Class L (left bundle branch block) stayed near F1 = 0, but so did the classifier trained on **real** data (TRTR F1 = 0.00). The data explains it: the L beats in training come from two patients (records 109, 207) and those in testing from two other patients (111, 214). L morphology is highly individual, so nothing learned from two people transfers to two others. Class R also has fully disjoint patients, yet it works, because its shape is consistent across people. The conclusion is that the limit here is the inter-patient variability of a class, not the generator. A random split would have hidden this completely.

## Results of the final model (V7)

Always tested on 48,877 real beats from 22 patients that the models never saw:

| Granularity | Scenario | Accuracy | Balanced acc. | Cohen's κ | Macro F1 | Weighted F1 |
|---|---|---|---|---|---|---|
| 8 MIT-BIH classes | TSTR (synthetic only) | 0.652 | 0.562 | 0.335 | **0.445** | 0.678 |
| | TRTR (real only) | 0.712 | 0.450 | 0.381 | 0.369 | 0.703 |
| | Hybrid (real + synthetic) | **0.734** | 0.525 | **0.446** | 0.435 | **0.733** |
| 5 AAMI classes | TSTR | 0.822 | 0.581 | 0.484 | 0.499 | 0.846 |
| | TRTR | 0.785 | 0.650 | 0.448 | **0.526** | 0.830 |
| | Hybrid | 0.799 | 0.622 | 0.464 | 0.514 | 0.836 |

How to read the TSTR macro F1 above TRTR (0.445 vs 0.369): it does **not** mean synthetic data is "better" than real data. The synthetic training set is class-balanced, while the real one is 73 % normal beats, and macro F1 rewards balance. The fair evidence of usefulness is **Hybrid vs TRTR** on the same real data: accuracy rises from 0.712 to 0.734 and macro F1 from 0.369 to 0.435.

<p align="center"><img src="figures/cgan_v7/f1_per_class.png" width="95%" alt="F1 per class in the three scenarios"></p>

Per-class distribution distances between real and synthetic beats (MMD², Fréchet, DTW) are in [`results/metryki_dystrybucyjne_per_klasa.csv`](results/metryki_dystrybucyjne_per_klasa.csv). These metrics do not rank the classes the same way, and they do not predict usefulness. Class A has the best MMD² of all classes and a low TSTR score, because it is compared with the training patients, not with the new ones.

## Limitations (stated plainly)

- **The gain depends on granularity.** At 8 classes the hybrid model beats real-only training. At the 5 AAMI groups it does not (macro F1 0.514 vs 0.526), because there L and R merge with N and the advantage on class R disappears.
- **Synthetic beats stay detectable.** A deep classifier separates them from real ones with about 99 % accuracy. They complement real data; they do not replace it.
- **Some classes remain weak.** A/S (atrial premature beats) is a known hard case in inter-patient classification. F and f have very few examples (class f comes mostly from a single record).
- **Not re-run for this release.** The data preparation scripts were re-run after cleanup and reproduce the thesis datasets exactly (identical class counts and R-R statistics). The training and evaluation scripts were not re-run (no trained weights, and a full run needs a GPU). The numbers above come from the original logs in `results/`.

## Repository structure

```
data_preparation/   MIT-BIH download, filtering, beat extraction, datasets, patient-split check
timegan/            Experiment A: adapted TimeGAN (based on mcps5601/TimeGAN-tensorflow2, MIT)
wgan_gp/            Experiment B: WGAN-GP V5, two-sample CNN test, spectral and NeuroKit2 diagnostics
cgan/               Final model: conditional GAN V7, TSTR/TRTR/Hybrid evaluation, distribution metrics
results/            Original logs and result tables from the thesis runs
figures/            Selected original plots
tests/              Compile check for every script
```

## How to run

Requirements: Python 3.10–3.12 and [uv](https://docs.astral.sh/uv/). All commands are run from the repository root.

```bash
uv sync                                                  # CPU; for NVIDIA GPUs: uv sync --extra gpu
uv run python data_preparation/download_mitdb.py         # ~90 MB from PhysioNet
uv run python data_preparation/dataset_cgan_vect.py      # 8-class dataset + R-R features (~3 min on CPU)
uv run python data_preparation/dataset_new.py            # normal-beat dataset for TimeGAN / WGAN-GP
uv run python data_preparation/verify_patient_split.py   # which patients provide classes L and R

uv run python cgan/cgan_vect_v7_tuned.py                 # train the final model (GPU recommended; ~1 h on an A100)
uv run python cgan/tstr_evaluation_v7_vect_tuned.py      # TSTR / TRTR / Hybrid evaluation
uv run python cgan/metryki.py                            # per-class distribution metrics
uv run python wgan_gp/wgan-gp-V5-self-attention.py       # Experiment B
uv run python timegan/train_timegan.py                   # Experiment A (long: hours)
uv run pytest                                            # compile check of all scripts
```

Some scripts contain a workaround for a CUDA (`ptxas`) issue on the university A100 cluster. It only adds library paths when they exist and does nothing on other machines.

## Tech stack and compute

Python, TensorFlow 2.16 / Keras, WFDB, SciPy, NeuroKit2, scikit-learn, fastdtw. Training ran on a university cluster node (AMD EPYC 7643, 180 GB RAM, NVIDIA A100 80 GB). The convolutional models trained in about 1 hour per variant (150 epochs). TimeGAN took 8.5–12.8 hours per run.

## About this project

This repository is a selected part of my master's thesis on generating synthetic ECG signals with GANs to augment minority arrhythmia classes. The thesis contains the full description of every experiment, iteration and metric. It is not published, but I am happy to share it on request.

The code is my original research code. This README and the English translation of the code comments were prepared with AI assistance.

## Credits and references

- **Data:** MIT-BIH Arrhythmia Database, Moody & Mark (2001), via PhysioNet ([physionet.org/content/mitdb](https://physionet.org/content/mitdb/)), Open Data Commons Attribution License v1.0. Goldberger et al., *PhysioBank, PhysioToolkit, and PhysioNet*, Circulation 2000.
- **TimeGAN:** Yoon, Jarrett & van der Schaar, *Time-series Generative Adversarial Networks*, NeurIPS 2019. TensorFlow 2 implementation by [mcps5601/TimeGAN-tensorflow2](https://github.com/mcps5601/TimeGAN-tensorflow2) (MIT License, see `timegan/TimeGAN_tensorflow2/LICENSE`). This repository contains my modified version.
- **Methods:** WGAN-GP (Gulrajani et al., 2017); SAGAN self-attention (Zhang et al., 2019); feature matching (Salimans et al., 2016); conditional GAN (Mirza & Osindero, 2014); FiLM (Perez et al., 2018); AC-GAN (Odena et al., 2017); projection discriminator (Miyato & Koyama, 2018); transitional conditioning (Shahbazi et al., 2022); checkerboard artifacts (Odena et al., 2016).

## License

MIT (see [LICENSE](LICENSE)). The TimeGAN files in `timegan/TimeGAN_tensorflow2/` keep their original MIT license.
