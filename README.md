# Synthetic ECG heartbeats with GANs for rare-arrhythmia augmentation

**English** | [Polski](README.pl.md)

Code from my master's thesis: generative models that create realistic, single-heartbeat ECG signals on demand, with the goal of filling the gaps that rare arrhythmias leave in training data for heartbeat classifiers.

Thesis title: *Using GANs to generate medical "deepfake" data for beneficial purposes* (Polish original: „Zastosowanie sieci GAN do generowania danych medycznych typu »deepfake« ale z pozytywnym przeznaczeniem”). Military University of Technology (Wojskowa Akademia Techniczna), Warsaw, MSc in Computer Science (Data Analysis), defended in September 2026.

## TL;DR

- **Problem.** Heartbeat classifiers learn the common cases well and the rare ones badly, because rare arrhythmias are rare in the data. Real patient ECGs are also hard to collect and share. Can a model *generate* realistic beats of a chosen type to fill these gaps?
- **What I built.** A data pipeline on the public MIT-BIH Arrhythmia Database and three generative architectures, tried one after another: a recurrent TimeGAN, a convolutional WGAN-GP and, as the final model, a **conditional GAN that generates any of 8 beat types on request**.
- **Result.** On class R (right bundle branch block), a classifier trained on real data scores **F1 = 0.07** on new patients, while one trained **only on synthetic beats** scores **F1 = 0.85 (precision 0.99)** (best of three settings, chosen on the test patients; see Limitations). The baseline conditional model scored **0.00** on this class, because it ignored the requested type. Across all 8 classes, adding synthetic beats to the real training data raises macro F1 from **0.369 to 0.435** (single run; see Limitations).
- **Equally important: the limits.** The gain disappears at the coarser 5-class level. The 8-class Hybrid gain is not consistent across generators (V6 and V7 gain, the variants with auxiliary-classifier weight 0 and 2 do not), so it cannot be attributed to conditioning quality, and with single runs its source is uncertain; class R is the clearest effect of conditioning. All numbers come from single runs. One class (L) fails for every model, including one trained on real data. In a two-sample test on the unconditional WGAN-GP (normal beats only), a deep classifier told synthetic from real beats with about 99 % accuracy; the final conditional model was not tested this way. The sections below explain all of this.

## Why this matters

ECG datasets are heavily imbalanced. In the test set used here, normal beats are 73 % of all beats, while two of the 8 classes (both fusion types) make up less than 1 % each. A model trained on such data is accurate "on average" and weak exactly where it matters: on the rare, clinically relevant beats. Synthetic data is one way to rebalance a dataset without collecting more patient recordings, which is slow, expensive and restricted by privacy rules.

The hard part is not *generating* something that looks like an ECG, but generating beats that are **useful**: they must carry the specific shape of their class, and that shape must transfer to patients the generator has never seen.

## Glossary (one line each)

- **ECG beat**: a small P wave, then a sharp spike (the QRS complex, whose top is the R peak), then a T wave.
- **R-R interval**: the time between consecutive heartbeats (R peak to R peak); it describes the rhythm.
- **Lead**: one electrode view of the heart's electrical activity. MIT-BIH has two leads per recording.
- **AAMI groups**: the standard grouping of beat types into 5 classes (N, S, V, F, Q), used to compare ECG classifiers.
- **GAN (Generative Adversarial Network)**: two networks trained against each other. A *generator* creates samples, and a *critic* (or *discriminator*) learns to tell them apart from real ones.
- **WGAN-GP**: a GAN variant with a more stable training signal (Wasserstein distance with a gradient penalty).
- **Conditional GAN (cGAN)**: a GAN that receives a label ("make a class-R beat") together with the random noise.
- **TSTR / TRTR / Hybrid**: three ways to train the same classifier, always **tested on real data from other patients**. TSTR = trained on synthetic beats only, TRTR = trained on real beats only (the reference), Hybrid = trained on real + synthetic.
- **Inter-patient split**: a split by recording: training and test beats come from different recordings (patients), with one exception described in the thesis (hybrid rule): record 102 is a training record, but its 56 class-f beats go to the test set. It is harder than a random split, but it is the honest test of generalization to new patients.
- **Macro F1**: the F1 score averaged over classes with equal weight, so rare classes count as much as common ones.
- **Balanced accuracy**: recall averaged over classes. **Cohen's κ**: agreement between predictions and true labels, corrected for agreement expected by chance.

## What is in this repository (and what is not)

| Included | Not included |
|---|---|
| Data preparation: MIT-BIH → filtered, R-peak-centred 256-sample beats + rhythm (R-R) features, inter-patient split | Trained model weights: they stayed on the university GPU cluster |
| Experiment A: my adaptation of TimeGAN (two example iterations out of many: the earliest preserved and the final one; git history from the original) | Intermediate experiments (WGAN-GP V1–V4, conditional V6, ablation variants) as separate files |
| Experiment B: unconditional WGAN-GP V5 + diagnostic tools | The full thesis text (unpublished) |
| Final model: conditional GAN V7 + TSTR/TRTR/Hybrid evaluation + distribution metrics | |
| Original logs, result tables and plots from the thesis runs (`results/`, `figures/`) | |

The code is the **original research code**, left as it was written. For this release I only cleaned it up: I translated comments and console messages to English, removed commented-out dead code, and changed file paths to a `data/` / `outputs/` layout. A small AST-based check confirmed that the logic of every function is unchanged. Plot titles and log messages in `results/` and `figures/` are the original outputs and are in Polish. The published scripts are the last preserved versions of the thesis code; some details may differ slightly from the final description in the thesis.

## Pipeline overview

```mermaid
flowchart LR
    A[MIT-BIH<br/>48 records, 2 leads, 360 Hz] --> B[Filtering<br/>1.2-120 Hz band-pass<br/>49-61 Hz band-stop]
    B --> C["Beat extraction<br/>256 samples ~0.71 s<br/>centred on the R peak<br/>(100 samples before, 156 after)<br/>+ R-R rhythm features"]
    C --> D["Inter-patient split<br/>24 training / 22 test records<br/>(of 48, 2 unused)<br/>class-f beats of record 102 → test"]
    D --> E["Training set<br/>N and paced capped at 5,000<br/>rare A/F/f augmented 3–5x<br/>(small shifts, ±5 % amplitude)<br/>28,094 beats"]
    D --> F[Test set<br/>untouched, real only<br/>48,877 beats]
    E --> G["Generative model<br/>cGAN V7"]
    G --> H[Synthetic beats<br/>5,000 per class]
    H --> I[Classifier: TSTR / Hybrid]
    E --> J[Classifier: TRTR]
    I --> K[Evaluation on real test patients]
    J --> K
    F --> K
```

This path (training set → model → synthetic beats → TSTR) uses the conditional model. TimeGAN (Experiment A) was trained on a separate set of normal beats from all 48 records, without a train/test split. The unconditional WGAN-GP went through several versions with different data setups; the thesis describes it under the inter-patient split, while the preserved V5 script reads the same all-records normal-beat set as TimeGAN (`data_preparation/dataset_new.py`).

The 8 beat classes follow MIT-BIH annotations: **N** normal, **L** left / **R** right bundle branch block, **A** atrial premature, **V** premature ventricular, **F** fusion of ventricular and normal, **/** paced, **f** fusion of paced and normal. Results are also reported on the 5 standard AAMI groups (N, S, V, F, Q).

## The research story: problem → hypothesis → experiment → decision

Version map: V1–V5 = unconditional WGAN-GP (normal beats only), V6 = first class-conditional model, V7 = final model.

### 1. Recurrent TimeGAN: a dead end, and why

**Hypothesis.** An ECG is a time series, so a model built for time series (TimeGAN, recurrent GRU cells) should fit.

**What happened.** The first goal was a 5.6-second segment (2,048 samples). Even on an 80 GB A100 this was so memory-hungry that the batch size had to drop to 32 (typical GANs use 128–256), and one run of 20,000 iterations took **12.8 hours**. The output was high-frequency noise: over thousands of steps the recurrent network "forgot" the sharp QRS complex (vanishing gradients). I shortened the window to 512 and then to 256 samples and fixed one failure after another, but training **never became stable**.

<details><summary>Debugging log</summary>

- **"Checkerboard" artifacts.** Upsampling layers created periodic stair-steps, and a verification CNN identified the synthetic beats with 99 % accuracy because of them. Fix: transposed convolutions with a kernel size divisible by the stride.
- **Blunted R peaks.** The output activation squeezed the peak values. Removing it exposed exploding gradients: the generator loss jumped from about 1–2 to more than 14 within about 100 iterations.
- **Unstable training.** Fixes: separate optimizers for the embedder, the generator and the discriminator (a slower one for the discriminator), gradient clipping, and skipping discriminator updates when it was already "winning".

</details>

**Result.** Between 2025-12-31 and 2026-04-28 I ran **31 training runs in 13 configurations**. The model produced noisy, ECG-like signals, but did not reproduce them on retraining, and after about 32,000 iterations it always collapsed into rectangular oscillations.

**Decision.** I stopped this line. Cutting the window from 2,048 to 256 samples removed the very advantage that justified a recurrent model (long-range memory), and published evaluations of TimeGAN on physiological signals report the same problem. *In git:* on top of the unchanged original implementation, `timegan/` shows **two example iterations** of my adaptation that I can still share: the earliest preserved one (2048-sample, single-channel) and the final one. They are not the full history of changes. Between them there were many more versions (the 13 configurations above), which were never version-controlled. The thesis describes them, and the run names survive in the cluster logs.

### 2. Convolutional WGAN-GP: the right shape, but a "fingerprint"

**New hypothesis.** A 256-sample beat is less a sequence than a **spatial pattern**: a sharp QRS complex on a flat background. Convolutions handle such patterns naturally. The generator upsamples with long kernels (15 samples), and the critic looks at the signal at three scales at once (kernels 5, 9, 15).

**Result on normal beats.** The morphology is right. NeuroKit2, a standard ECG analysis library, finds the characteristic waves at a similar or higher rate in synthetic beats than in real ones:

| Wave | R | P | Q | S | T |
|---|---|---|---|---|---|
| Real beats | 100.0 % | 98.4 % | 93.9 % | 99.9 % | 85.6 % |
| Synthetic beats | 100.0 % | 99.6 % | 96.1 % | 100.0 % | 93.3 % |

The mean spectrum and the autocorrelation match the real data as well:

<p align="center"><img src="figures/wgan_gp/spectrum_ch0.png" width="80%" alt="Mean FFT spectrum, real vs synthetic"></p>

**But.** An independent CNN classifier, trained to tell real from synthetic beats (a two-sample test), still separated them almost perfectly. Why this matters: a detector at 50 % accuracy means the two sets are indistinguishable, while near 100 % means the synthetic beats are trivially detectable. The worry is that a classifier trained on synthetic beats then learns the generator's artifacts instead of cardiology.

The V2 baseline already had spectral and segment-edge (boundary) losses. V3 tuned the statistical loss terms, V4 added DC-offset and 50 Hz notch-band losses, and V5 added self-attention and feature matching. The statistics moved closer to the real data, but the detectability barely changed:

| Version | Change | CNN real-vs-synthetic accuracy (50 % = indistinguishable) |
|---|---|---|
| V2 | baseline (spectral + boundary losses) | 99.80 % |
| V3 | tuned statistical loss terms | 99.60 % |
| V4 | + DC and notch-band losses | 98.95 % |
| V5 | + self-attention + feature matching | 99.65 % |

**Decision.** This is the known "GAN fingerprint" effect: generators leave multi-scale structural traces that simple statistics do not capture but a deep network does. More model capacity did not remove it. So I **changed the success criterion**: from "indistinguishable from real" to "**useful for the downstream task**", measured with TSTR on real patients.

### 3. Conditional GAN: the model ignored the requested class

**Problem.** The baseline conditional model (V6) received the class label once, at its input, and by the deeper layers the label was effectively "forgotten". For classes whose shape differs only subtly from normal beats, it generated an averaged normal beat regardless of the label. A classifier trained on its output scored **F1 = 0.00 on class R**. The literature calls this collapse by conditioning.

**Fix (V7).** The plain idea: inject the label at every layer, and make the critic also guess the class. Three components:

1. **Label at every layer (FiLM modulation).** In *every* generator block the label rescales and shifts the features, so its information cannot wash out.
2. **Critic also guesses the class (auxiliary classifier head, AC-GAN).** The generator is rewarded when its beat is recognizable as the requested class.
3. **Shape first, classes later (transitional conditioning).** The weight of the conditioning terms rises linearly from 0 to 1 over the first 15 epochs. The model first learns the general ECG shape from all data, then learns to separate the classes. In the last preserved training script the warm-up scales the auxiliary-classifier terms.

The generator also outputs the 3-number rhythm vector (R-R intervals: previous, next, local median) that belongs to the beat. The critic receives both the beat and its rhythm vector and also checks whether they fit the requested label (projection discriminator).

<p align="center"><img src="figures/cgan_v7/samples_e150.png" width="70%" alt="Synthetic beats of all 8 classes generated by the final model"></p>
<p align="center"><em>Synthetic beats from the final model, three per class (rows: N, L, R, A, V, F, /, f; blue: channel 1 (MLII in most records), orange: channel 2 (second lead, V1 in most records)).</em></p>

### 4. Ablation: FiLM vs auxiliary-classifier weight

My hypothesis was that the auxiliary classifier would do most of the work. The ablation showed otherwise:

| Configuration | Class R: precision / recall / F1 (TSTR) | Macro F1, 8 classes (TSTR) | TSTR / TRTR ratio |
|---|---|---|---|
| V6 baseline | 0.000 / 0.000 / 0.000 | 0.286 | 0.77 |
| V7, auxiliary classifier off (FiLM only) | 0.356 / 0.767 / 0.486 | 0.390 | 1.13 |
| **V7, auxiliary classifier weight 1 (final)** | **0.989 / 0.745 / 0.850** | **0.445** | **1.20** |
| V7, auxiliary classifier weight 2 | 0.819 / 0.231 / 0.360 | 0.358 | 0.98 |

V6: none of the 1,650 real class-R test beats was recognized (the 7 beats it predicted as R were all wrong). The ratio column is the macro F1 of synthetic-only training (TSTR) divided by that of real-only training (TRTR); each row has its own real-data baseline.

- **FiLM alone** brought class R back from 0 to 0.49. Carrying the label to every resolution level was the key fix.
- **The auxiliary classifier weight.** Without the auxiliary classifier (FiLM only), recall on class R is high (0.767) but precision is low (0.356). A moderate weight (1) raises precision to 0.989 while keeping recall at 0.745 (best F1, 0.850). A weight of 2 lowers both precision (0.819) and recall (0.231): too strong an emphasis on class recognizability disturbs generation. The dependence is non-monotonic, with the optimum at weight 1 (see Limitations on how this weight was chosen).

### 5. Class L: a data limit, not a model limit

Class L (left bundle branch block) stayed near F1 = 0, but so did the classifier trained on **real** data (TRTR F1 = 0.00). The data explains it: the L beats in training come from two patients (records 109, 207) and those in testing from two other patients (111, 214). L morphology is highly individual, so what is learned from two people does not transfer to two others: a classifier trained on real L beats from two people labels 66 % of the other two people's L beats as normal (TRTR confusion matrix). Class R also has fully disjoint patients, yet it works, because its shape is consistent across people. The conclusion is that the limit here is the inter-patient variability of a class, not the generator. A random (intra-patient) split would likely have hidden this.

## Results of the final model (V7)

Always tested on 48,877 real beats that the models never saw: beats from 22 test recordings plus the class-f beats of training record 102 (hybrid rule from the thesis, 56 beats).

**What to look at first:** macro F1 (rare classes count as much as common ones) and the **Hybrid vs TRTR** rows.

**How to read TSTR vs TRTR.** TSTR macro F1 is above TRTR (0.445 vs 0.369), but this does **not** mean synthetic data is "better" than real data. The two training sets differ in balance: the synthetic set has exactly 5,000 beats per class, while the real one ranges from 5,000 beats (N and paced, after capping; 17.8 % each) down to 1,998 (f; 7.1 %). The fairer evidence of usefulness is **Hybrid vs TRTR** on the same real data, which holds at the 8-class level: accuracy rises from 0.712 to 0.734 and macro F1 from 0.369 to 0.435. At the 5 AAMI groups the hybrid set is built differently (see Limitations).

| Granularity | Scenario | Accuracy | Balanced acc. | Cohen's κ | Macro F1 | Weighted F1 |
|---|---|---|---|---|---|---|
| 8 MIT-BIH classes | TSTR (synthetic only) | 0.652 | **0.562** | 0.335 | **0.445** | 0.678 |
| | TRTR (real only) | 0.712 | 0.450 | 0.381 | 0.369 | 0.703 |
| | Hybrid (real + synthetic) | **0.734** | 0.525 | **0.446** | 0.435 | **0.733** |
| 5 AAMI classes | TSTR | **0.822** | 0.581 | **0.484** | 0.499 | **0.846** |
| | TRTR | 0.785 | **0.650** | 0.448 | **0.526** | 0.830 |
| | Hybrid | 0.799 | 0.622 | 0.464 | 0.514 | 0.836 |

Bold = best value in each column within a granularity block. Balanced accuracy and Cohen's κ are defined in the glossary.

<p align="center"><img src="figures/cgan_v7/f1_per_class.png" width="95%" alt="F1 per class in the three scenarios"></p>

For scale: a macro F1 near 0.4 is low in absolute terms. Four of the eight classes (L, A, F, f) stay below 0.2 F1 in every scenario, so the averages are driven by a few classes.

Statistical distances (MMD², Fréchet, DTW) measure how close synthetic beats are to the training beats. They don't predict usefulness: class A is the closest of all classes by MMD², yet a classifier trained on it does poorly on new patients. Per-class values are in [`results/metryki_dystrybucyjne_per_klasa.csv`](results/metryki_dystrybucyjne_per_klasa.csv).

Original logs behind the tables:

| Folder / file | Configuration |
|---|---|
| `results/tstr_evaluation_v6_vect/` | V6 baseline |
| `results/tstr_evaluation_v7abl_vect/` | V7, auxiliary-classifier weight 0 (FiLM only) |
| `results/tstr_evaluation_v7_vect/` | V7, auxiliary-classifier weight 2 |
| `results/tstr_evaluation_v7tun_vect/` | V7, auxiliary-classifier weight 1 (final) |
| `results/cnn_fooling_wszystkie_wersje.csv` | Two-sample CNN test, V2–V5 |
| `results/metryki_dystrybucyjne_per_klasa.csv` | Distribution metrics |
| `results/cgan_vect_datasets/dataset.log` | Dataset build |

## Limitations (stated plainly)

- **The gain depends on granularity.** At 8 classes the hybrid model beats real-only training. At the 5 AAMI groups it does not (macro F1 0.514 vs 0.526). In that scenario the hybrid set received no synthetic beats for the N and Q groups and is capped at 5,000 per group (25,000 beats, against 28,094 real beats in TRTR), so it is not trained on the same real data.
- **The Hybrid gain is not consistent across generators.** Like the final V7 (macro F1 0.435 vs 0.369), the baseline V6 improves on its TRTR (0.447 vs 0.373), while the V7 variants with auxiliary-classifier weight 0 and 2 show no gain over their TRTR (0.339 vs 0.346 and 0.326 vs 0.365). So the Hybrid gain cannot be attributed to conditioning quality, and with single runs its source is uncertain. There is also no matched control that rebalances the real data alone, so the comparison is between training recipes. Class R alone accounts for about 83 % of the 8-class macro F1 difference between Hybrid and TRTR. The class-R result (section 4) is the clearest effect of conditioning.
- **All numbers come from single runs.** TRTR retrained on identical real data varies between 0.346 and 0.373 macro F1, so differences of about 0.02 are within run-to-run noise. The TSTR/TRTR ratio in the ablation table divides by each row's own TRTR.
- **The final configuration was chosen on the test patients.** The auxiliary-classifier weight 1 was chosen after seeing the results of weight 2 on the test patients (there was no separate validation set of held-out patients), so the class-R F1 of 0.85 is an optimistic, best-of-three estimate.
- **Detectability was measured only for the unconditional model.** The two-sample CNN test (about 99 % accuracy) was run on the unconditional WGAN-GP (versions V2–V5, normal beats). The final conditional model V7 was not tested this way. Synthetic beats should be treated as a complement to real data, not a replacement.
- **Some classes remain weak.** A/S (atrial premature beats) is a known hard case in inter-patient classification. F and f have very few examples (class f comes mostly from a single record).
- **R-R features include non-beat annotations.** R-R features are measured between consecutive annotations of the MIT-BIH annotation file, including non-beat annotations (e.g. rhythm-change or noise markers). This affects 4.21 % of the beats in the 8 classes (4,431 of 105,367), and 470 of them get an artificially short previous R-R interval (< 0.25 s).
- **MMD² values are indicative.** The MMD² implementation chooses the kernel bandwidth (median heuristic) separately for each of its three terms, so the MMD² values should be treated as indicative.
- **Verified for this release, and what was not re-run.** The data preparation scripts were re-run after cleanup and reproduce the thesis datasets exactly (identical class counts and R-R statistics). Every model (TimeGAN, WGAN-GP V5, cGAN V7, the TSTR classifier) was smoke-tested in the documented environment: built and run for one training step on random data. Full training and evaluation were not re-run (no trained weights, and a full run needs a GPU). The numbers above come from the original logs in `results/`.

## Conclusions and further work (from the thesis)

Conclusions of the thesis, answering its research questions:

1. A convolutional GAN based on the Wasserstein distance generates morphologically correct ECG beats and, on short segments, does this better than the recurrent architecture.
2. Well-designed conditioning, above all FiLM delivering the class information to every resolution level of the generator, overcomes collapse by conditioning: the model regained the ability to generate class R.
3. Synthetic beats bring a measurable gain in augmentation, shown by Hybrid beating TRTR. The re-check done for this repository narrows this conclusion: the gain is not consistent across generators (see Limitations).
4. The method is limited not by generation quality but by the inter-patient variability of some classes and by the persistent statistical detectability of synthetic beats.

Directions for further work named in the thesis:

- Hybrid architectures that combine local feature extraction with modelling of global dependencies in a way better matched to the ECG signal, because even self-attention did not remove the detectability of synthetic beats.
- For classes with high inter-patient variability (L, A): approaches that take the individual patient's characteristics into account, or much larger and more varied datasets for rare classes.
- Diffusion models (outside the scope of the thesis). Since the main limit turned out to be the data split rather than the model family, they might improve generation fidelity but would not necessarily solve generalization to new patients.

## What I would do differently

- Hold out a separate validation set of patients for model selection, so the test patients are used only for the final evaluation.
- Set validation patients aside before augmentation for the classifier's early stopping. In the thesis code the early-stopping validation set was sampled from the augmented training set, so augmented copies of the same beat can land in both training and validation.
- Compute R-R intervals only between beat annotations.
- Run several random seeds per configuration and report mean ± std instead of single runs.
- Run the two-sample detectability test on the conditional model as well, not only on the unconditional WGAN-GP.
- Check the split at patient level against the MIT-BIH documentation, not only at record level.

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

All scripts were run with the legacy Keras 2 API (TensorFlow 2.16 + `tf-keras`), so set `TF_USE_LEGACY_KERAS=1` before running any script (on Windows/PowerShell: `$env:TF_USE_LEGACY_KERAS=1`). Without it, TimeGAN and the TSTR evaluation fail under Keras 3.

The training scripts for WGAN-GP V5 and the conditional GAN use XLA compilation (`jit_compile=True`) and are meant for a GPU. On a CPU the first training step can take tens of minutes to compile. The data-preparation scripts run fine on a CPU.

```bash
export TF_USE_LEGACY_KERAS=1                             # Windows/PowerShell: $env:TF_USE_LEGACY_KERAS=1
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

The diagnostic scripts `wgan_gp/spectral_diagnostics.py` and `wgan_gp/peaks_detection.py` load the V4 generator (an earlier architecture without self-attention; its training script is not included). `wgan_gp/cnn_dyskryminator_wgan_V25.py` evaluates V2–V5 checkpoints and skips missing ones. They were kept as the tools that produced the thesis figures and tables.

Some scripts contain a workaround for a CUDA (`ptxas`) issue on the university A100 cluster. It only adds library paths when they exist and does nothing on other machines.

## Tech stack and compute

Python, TensorFlow 2.16 with `tf-keras` (legacy Keras 2 API), WFDB, SciPy, NeuroKit2, scikit-learn. Training ran on a university cluster node (AMD EPYC 7643, 180 GB RAM, NVIDIA A100 80 GB). The convolutional models trained in about 1 hour per variant (150 epochs for the conditional GAN). TimeGAN took 8.5–12.8 hours per run.

## About this project

This repository is a selected part of my master's thesis on generating synthetic ECG signals with GANs to augment minority arrhythmia classes. The thesis contains the full description of every experiment, iteration and metric. The thesis is not published; this repository presents a selected part of it.

Contact: [LinkedIn](https://www.linkedin.com/in/jakub-kojlo/).

The code is my original research code. This README and the English translation of the code comments were prepared with AI assistance.

## Credits and references

- **Data:** MIT-BIH Arrhythmia Database, Moody & Mark (2001), via PhysioNet ([physionet.org/content/mitdb](https://physionet.org/content/mitdb/)), Open Data Commons Attribution License v1.0. Goldberger et al., *PhysioBank, PhysioToolkit, and PhysioNet*, Circulation 2000.
- **TimeGAN:** Yoon, Jarrett & van der Schaar, *Time-series Generative Adversarial Networks*, NeurIPS 2019. TensorFlow 2 implementation by [mcps5601/TimeGAN-tensorflow2](https://github.com/mcps5601/TimeGAN-tensorflow2) (MIT License, see `timegan/TimeGAN_tensorflow2/LICENSE`). In `timegan/TimeGAN_tensorflow2/`, `layer_norm_module.py`, `model_utils.py` and the `__init__.py` files are the upstream files unchanged (git history: commit `d5ff503`); `timegan.py` and the five network modules (embedder, recovery, generator, supervisor, discriminator) are upstream files modified by me, and `timegan/train_timegan.py` is my own.
- **Methods:** WGAN-GP (Gulrajani et al., 2017); SAGAN self-attention (Zhang et al., 2019); feature matching (Salimans et al., 2016); conditional GAN (Mirza & Osindero, 2014); FiLM (Perez et al., 2018); AC-GAN (Odena et al., 2017); projection discriminator (Miyato & Koyama, 2018); transitional conditioning (Shahbazi et al., 2022); checkerboard artifacts (Odena et al., 2016).

## License

MIT (see [LICENSE](LICENSE)). The TimeGAN files in `timegan/TimeGAN_tensorflow2/` keep their original MIT license.
