# -*- coding: utf-8 -*-
"""
Conditional WGAN-GP - final model V7 ("tuned"): signal (256x2) + R-R vector (3).

V7 = the V6 (VECT) conditional model below + the "V7" block in the configuration:
FiLM conditioning in every generator block, an auxiliary classifier head in the
critic (AC-GAN) and transitional conditioning (warm-up of the conditioning weight).
The thesis lambda_ac corresponds to the generator-side weight AC_LAMBDA_G (2.0 in
the earlier V7 run, 1.0 in this tuned version). The lambda_ac = 0 and 2 runs were
separate training runs; their exact settings are not preserved in this repository.

V6 (VECT) fixes with respect to the previous version:
  1. R-R normalized with z-score when loading (statistics from rr_stats.npz).
     Reason: raw seconds (0.3-3.1 s) had very different scales between classes,
     which destabilized the gradient penalty (norm computed on the joint vector).
  2. The generator's R-R head now has a LINEAR output (was relu).
     Reason: after z-scoring, R-R values can be negative - relu would clip them.
  3. The critic has a STRONGER R-R branch (Dense 64) and projects the signal to a
     comparable dimension before fusion. After z-scoring the gradients have a
     comparable scale -> stable training (before, R-R made the results worse).
  4. Plots and diagnostics denormalize R-R back to seconds (readability).
"""

import os
import sys
import site

# ptxas fix for the university A100 cluster: add the pip-installed CUDA libraries
# to PATH/LD_LIBRARY_PATH. Harmless where these paths do not exist.
try:
    site_packages = site.getsitepackages()[0]
    nvidia_base = os.path.join(site_packages, "nvidia")
    nvcc_bin = os.path.join(nvidia_base, "cuda_nvcc", "bin")
    libs_to_add = [
        os.path.join(nvidia_base, "cudnn", "lib"),
        os.path.join(nvidia_base, "cuda_nvcc", "lib"),
        os.path.join(nvidia_base, "cuda_runtime", "lib"),
        os.path.join(nvidia_base, "cufft", "lib"),
        os.path.join(nvidia_base, "cublas", "lib"),
    ]
    if os.path.exists(nvcc_bin):
        os.environ["PATH"] = nvcc_bin + os.pathsep + os.environ.get("PATH", "")
    current_ld = os.environ.get("LD_LIBRARY_PATH", "")
    for lib_path in libs_to_add:
        if os.path.exists(lib_path):
            current_ld = lib_path + os.pathsep + current_ld
    os.environ["LD_LIBRARY_PATH"] = current_ld
except Exception as e:
    print(f"[Warning] {e}")

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np
import tensorflow as tf
tf.config.optimizer.set_jit(True)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from tensorflow.keras.models import Model
from tensorflow.keras import Input
from tensorflow.keras.layers import (
    Dense, Reshape, UpSampling1D, Conv1D, Flatten, LeakyReLU,
    LayerNormalization, Dropout, Concatenate, Lambda
)
from tensorflow.keras.optimizers import Adam
from tqdm import tqdm

tf.get_logger().setLevel("ERROR")

# ============================================
# CONFIGURATION
# ============================================
SEQ_LEN = 256
NUM_CHANNELS = 2
NUM_CLASSES = 8
RR_DIM = 3
LATENT_DIM = 128
BATCH_SIZE = 128
EPOCHS = 150
CRITIC_STEPS = 5
GP_LAMBDA = 10.0

SPECTRAL_LAMBDA = 1.0
BOUNDARY_LAMBDA = 1.0
DC_LAMBDA = 5.0
NOTCH_LAMBDA = 3.0
RR_LAMBDA = 2.0          # additional MAE loss on R-R (helps the generator)

# === V7: AC-GAN + transitional conditioning ===
# Auxiliary classifier head in the critic (AC-WGAN-GP, Adib et al. 2022).
# Enforces morphological separability of the classes - key for L and R, which
# collapsed to N in V6 (TSTR F1 L=0.001, R=0.000).
AC_LAMBDA_C = 1.0        # weight of the classifier cross-entropy in the critic loss
AC_LAMBDA_G = 1.0        # TUNING: 2.0->1.0. A weaker AC push on the generator =
                         # more diverse synthetics. Goal: raise the recall of R
                         # (with 2.0: precision 0.82 but recall only 0.23) and recover HYBRID.

# Transitional conditioning (Shahbazi et al. ICLR 2022):
# for the first WARMUP_EPOCHS the conditioning weight (AC + projection) grows
# linearly 0->1. The generator first learns the shared ECG morphology (stable),
# then separates the classes. Prevents early collapse of the small classes.
COND_WARMUP_EPOCHS = 15

SAMPLING_RATE = 360
NOTCH_IDX_LOW = int(48 * SEQ_LEN / SAMPLING_RATE)
NOTCH_IDX_HIGH = int(62 * SEQ_LEN / SAMPLING_RATE)

CLASSES_ORDER = ['N', 'L', 'R', 'A', 'V', 'F', '/', 'f']

CLASS_WEIGHTS = {
    'N': 1.0, 'L': 1.0, 'R': 1.0, 'V': 1.0, '/': 1.0,
    'A': 2.0, 'F': 2.0, 'f': 2.0,
}
CLASS_WEIGHTS_VECTOR = tf.constant([CLASS_WEIGHTS[c] for c in CLASSES_ORDER], dtype=tf.float32)

TFRECORD_PATH = "data/processed/cgan_vect_datasets/train.tfrecord"
RR_STATS_PATH = "data/processed/cgan_vect_datasets/rr_stats.npz"
CKPT_DIR = "outputs/checkpoints_cgan_v7tun_vect"

# ============================================
# LOADING R-R STATISTICS (z-score)
# ============================================
def load_rr_stats(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing R-R statistics: {path}. Run data_preparation/dataset_cgan_vect.py first")
    data = np.load(path)
    mean = data["mean"].astype(np.float32)
    std = data["std"].astype(np.float32)
    print(f"[*] Loaded R-R statistics: mean={mean}, std={std}")
    return mean, std

RR_MEAN, RR_STD = load_rr_stats(RR_STATS_PATH)
RR_MEAN_TF = tf.constant(RR_MEAN, dtype=tf.float32)
RR_STD_TF = tf.constant(RR_STD, dtype=tf.float32)


# ============================================
# DATASET (z-score R-R normalization when loading)
# ============================================
def parse_example(example_proto):
    feature_description = {
        'signal': tf.io.FixedLenFeature([SEQ_LEN * NUM_CHANNELS], dtype=tf.float32),
        'label':  tf.io.FixedLenFeature([NUM_CLASSES], dtype=tf.float32),
        'rr_features': tf.io.FixedLenFeature([RR_DIM], dtype=tf.float32),
    }
    ex = tf.io.parse_single_example(example_proto, feature_description)
    signal = tf.reshape(ex['signal'], (SEQ_LEN, NUM_CHANNELS))
    label = ex['label']
    # z-score normalization of R-R
    rr = (ex['rr_features'] - RR_MEAN_TF) / RR_STD_TF
    return signal, rr, label


def load_dataset(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing: {path}")
    ds = tf.data.TFRecordDataset(path)
    ds = ds.map(parse_example, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.shuffle(16384)
    ds = ds.batch(BATCH_SIZE, drop_remainder=True)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


# ============================================
# GENERATOR (FiLM conditioning at every level + linear R-R head)
# ============================================
def film_modulation(feat, label, n_filters, name):
    """
    FiLM (Perez et al. 2018): feature modulation by the class label.
    Produces a per-channel scale (gamma) and shift (beta) from the label and
    applies feat * (1 + gamma) + beta. This keeps the class information 'fresh'
    at every resolution -> the generator can shape the QRS morphology locally
    (key for L/R vs N).
    """
    gamma = Dense(n_filters, name=f"{name}_gamma")(label)
    beta = Dense(n_filters, name=f"{name}_beta")(label)
    gamma = Reshape((1, n_filters))(gamma)
    beta = Reshape((1, n_filters))(beta)
    return Lambda(
        lambda t: t[0] * (1.0 + t[1]) + t[2],
        name=f"{name}_apply"
    )([feat, gamma, beta])


def define_generator():
    noise_input = Input(shape=(LATENT_DIM,), name="noise")
    label_input = Input(shape=(NUM_CLASSES,), name="label")
    x = Concatenate(name="concat_noise_label")([noise_input, label_input])

    # === SIGNAL HEAD ===
    base_steps = SEQ_LEN // 16
    sig = Dense(base_steps * 256)(x)
    sig = LeakyReLU(0.2)(sig)
    sig = Reshape((base_steps, 256))(sig)

    for i, filters in enumerate([256, 128, 64, 32]):
        sig = UpSampling1D(size=2)(sig)
        sig = Conv1D(filters, kernel_size=15, padding="same")(sig)
        sig = LayerNormalization()(sig)
        # FiLM: inject the label at this resolution level
        sig = film_modulation(sig, label_input, filters, name=f"film_{i}")
        sig = LeakyReLU(0.2)(sig)

    sig = Conv1D(16, kernel_size=7, padding="same")(sig)
    sig = LeakyReLU(0.2)(sig)
    out_signal = Conv1D(NUM_CHANNELS, kernel_size=5, padding="same",
                        activation="tanh", name="out_signal")(sig)

    # === R-R HEAD (LINEAR output - z-scores can be negative) ===
    rr = Dense(64)(x)
    rr = LeakyReLU(0.2)(rr)
    rr = Dense(32)(rr)
    rr = LeakyReLU(0.2)(rr)
    out_rr = Dense(RR_DIM, activation="linear", name="out_rr_features")(rr)

    return Model([noise_input, label_input], [out_signal, out_rr], name="Generator")


# ============================================
# CRITIC (stronger R-R branch + balanced dimensions)
# ============================================
def minibatch_stddev_layer(x):
    batch_size = tf.shape(x)[0]
    time_steps = tf.shape(x)[1]
    mean = tf.reduce_mean(x, axis=0, keepdims=True)
    variance = tf.reduce_mean(tf.square(x - mean), axis=0, keepdims=True)
    stddev = tf.sqrt(variance + 1e-8)
    mean_stddev = tf.reduce_mean(stddev)
    new_channel = tf.fill([batch_size, time_steps, 1], mean_stddev)
    return tf.concat([x, new_channel], axis=-1)


def define_critic():
    signal_input = Input(shape=(SEQ_LEN, NUM_CHANNELS), name="signal")
    rr_input = Input(shape=(RR_DIM,), name="rr_features")
    label_input = Input(shape=(NUM_CLASSES,), name="label")

    # --- Signal features (multi-scale) ---
    branches = []
    for k in [5, 9, 15]:
        x = signal_input
        for filters in [64, 128, 256]:
            x = Conv1D(filters, kernel_size=k, strides=2, padding="same")(x)
            x = LayerNormalization()(x)
            x = LeakyReLU(0.2)(x)
            x = Dropout(0.2)(x)
        x = Lambda(minibatch_stddev_layer)(x)
        branches.append(Flatten()(x))

    sig_features_raw = Concatenate(name="critic_sig_features")(branches)
    # Project the signal to a compact dimension (balanced with R-R)
    sig_proj = Dense(128)(sig_features_raw)
    sig_proj = LeakyReLU(0.2)(sig_proj)

    # --- R-R branch (strengthened) ---
    rr = Dense(64)(rr_input)
    rr = LeakyReLU(0.2)(rr)
    rr = Dense(64)(rr)
    rr = LeakyReLU(0.2)(rr)

    # Balanced fusion: 128 (signal) vs 64 (R-R)
    features = Concatenate(name="critic_combined_features")([sig_proj, rr])

    h = Dense(256)(features)
    h = LayerNormalization()(h)
    h = LeakyReLU(0.2)(h)
    unconditional_score = Dense(1, name="unconditional_score")(h)

    label_emb_dim = features.shape[-1]
    label_emb = Dense(label_emb_dim, name="label_embedding")(label_input)

    projection_score = Lambda(
        lambda x: tf.reduce_sum(x[0] * x[1], axis=-1, keepdims=True),
        name="projection_score"
    )([label_emb, features])

    logit = Lambda(lambda x: x[0] + x[1], name="final_logit")([unconditional_score, projection_score])

    # === V7: auxiliary classifier head (AC-GAN) ===
    # Second critic output: class logits, trained with cross-entropy.
    # It forces the generated signal to be RECOGNIZABLE as its class,
    # not an averaged N. The main mechanism meant to rescue L and R.
    aux_logits = Dense(NUM_CLASSES, name="aux_class_logits")(h)

    return Model([signal_input, rr_input, label_input],
                 [logit, aux_logits], name="Critic")


# ============================================
# LOSSES
# ============================================
def spectral_loss(real, fake):
    real_fft = tf.abs(tf.signal.rfft(tf.transpose(real, [0, 2, 1])))
    fake_fft = tf.abs(tf.signal.rfft(tf.transpose(fake, [0, 2, 1])))
    return tf.reduce_mean(tf.abs(tf.math.log(real_fft + 1e-6) - tf.math.log(fake_fft + 1e-6)))

def boundary_loss(fake, n_boundary=25):
    return tf.reduce_mean(tf.abs(fake[:, :n_boundary, :])) + tf.reduce_mean(tf.abs(fake[:, -n_boundary:, :]))

def dc_loss(fake):
    return tf.reduce_mean(tf.abs(tf.reduce_mean(fake, axis=1)))

def notch_match_loss(real, fake):
    real_fft = tf.abs(tf.signal.rfft(tf.transpose(real, [0, 2, 1])))
    fake_fft = tf.abs(tf.signal.rfft(tf.transpose(fake, [0, 2, 1])))
    return tf.reduce_mean(tf.abs(real_fft[..., NOTCH_IDX_LOW:NOTCH_IDX_HIGH]
                                 - fake_fft[..., NOTCH_IDX_LOW:NOTCH_IDX_HIGH]))

def rr_match_loss(real_rr, fake_rr):
    """MAE on normalized R-R - helps the generator match the per-class R-R distribution."""
    return tf.reduce_mean(tf.abs(real_rr - fake_rr))

def aux_class_loss(aux_logits, labels_onehot):
    """Cross-entropy of the auxiliary head (AC-GAN). Enforces class separability."""
    return tf.reduce_mean(
        tf.nn.softmax_cross_entropy_with_logits(labels=labels_onehot, logits=aux_logits)
    )

def class_weighted_adv_loss(logits, labels_onehot):
    weights = tf.reduce_sum(labels_onehot * CLASS_WEIGHTS_VECTOR, axis=-1, keepdims=True)
    return -tf.reduce_mean(weights * logits)


# ============================================
# TRAIN STEP
# ============================================
@tf.function(jit_compile=True)
def train_step(real_batch, real_rr, real_labels, generator, critic, g_opt, c_opt, cond_w):
    bs = tf.shape(real_batch)[0]

    for _ in range(CRITIC_STEPS):
        z = tf.random.normal([bs, LATENT_DIM])
        with tf.GradientTape() as tape:
            fake_signal, fake_rr = generator([z, real_labels], training=True)
            c_real, aux_real = critic([real_batch, real_rr, real_labels], training=True)
            c_fake, _ = critic([fake_signal, fake_rr, real_labels], training=True)

            alpha = tf.random.uniform([bs, 1, 1], 0.0, 1.0)
            alpha_rr = tf.reshape(alpha, [bs, 1])
            interp_signal = real_batch * alpha + fake_signal * (1.0 - alpha)
            interp_rr = real_rr * alpha_rr + fake_rr * (1.0 - alpha_rr)

            with tf.GradientTape() as gp_tape:
                gp_tape.watch([interp_signal, interp_rr])
                pred, _ = critic([interp_signal, interp_rr, real_labels], training=True)

            grads = gp_tape.gradient(pred, [interp_signal, interp_rr])
            grad_sig_flat = tf.reshape(grads[0], [bs, -1])
            grad_rr_flat = tf.reshape(grads[1], [bs, -1])
            grads_concat = tf.concat([grad_sig_flat, grad_rr_flat], axis=1)
            norm = tf.sqrt(tf.reduce_sum(tf.square(grads_concat), axis=1) + 1e-12)
            gp = tf.reduce_mean((norm - 1.0) ** 2)

            wasserstein_estimate = tf.reduce_mean(c_real) - tf.reduce_mean(c_fake)
            # AC-GAN: the classifier learns on REAL samples (true morphology)
            c_aux = aux_class_loss(aux_real, real_labels)
            c_loss = -wasserstein_estimate + GP_LAMBDA * gp + cond_w * AC_LAMBDA_C * c_aux

        c_grads = tape.gradient(c_loss, critic.trainable_variables)
        c_opt.apply_gradients(zip(c_grads, critic.trainable_variables))

    z = tf.random.normal([bs, LATENT_DIM])
    with tf.GradientTape() as tape:
        fake_signal, fake_rr = generator([z, real_labels], training=True)
        c_fake, aux_fake = critic([fake_signal, fake_rr, real_labels], training=True)

        g_adv = class_weighted_adv_loss(c_fake, real_labels)
        g_spec = spectral_loss(real_batch, fake_signal)
        g_bound = boundary_loss(fake_signal)
        g_dc = dc_loss(fake_signal)
        g_notch = notch_match_loss(real_batch, fake_signal)
        g_rr = rr_match_loss(real_rr, fake_rr)
        # AC-GAN: the generator must produce a signal recognizable as its class
        g_aux = aux_class_loss(aux_fake, real_labels)

        g_loss = (g_adv
                  + SPECTRAL_LAMBDA * g_spec
                  + BOUNDARY_LAMBDA * g_bound
                  + DC_LAMBDA * g_dc
                  + NOTCH_LAMBDA * g_notch
                  + RR_LAMBDA * g_rr
                  + cond_w * AC_LAMBDA_G * g_aux)

    g_grads = tape.gradient(g_loss, generator.trainable_variables)
    g_opt.apply_gradients(zip(g_grads, generator.trainable_variables))

    return c_loss, g_loss, g_spec, g_bound, g_dc, g_notch, g_rr, g_aux, wasserstein_estimate


# ============================================
# UTILS
# ============================================
def denorm_rr(rr_norm):
    """Back to seconds (for plots/diagnostics)."""
    return rr_norm * RR_STD + RR_MEAN


def plot_samples_per_class(generator, epoch, n_per_class=3):
    fig, axs = plt.subplots(NUM_CLASSES, n_per_class, figsize=(4*n_per_class, 2*NUM_CLASSES))
    for cls_idx in range(NUM_CLASSES):
        for j in range(n_per_class):
            z = tf.random.normal([1, LATENT_DIM])
            label = tf.one_hot([cls_idx], NUM_CLASSES)
            fake_signal, fake_rr = generator([z, label], training=False)
            fake = fake_signal.numpy()[0]
            rr_vals = denorm_rr(fake_rr.numpy()[0])

            ax = axs[cls_idx, j] if n_per_class > 1 else axs[cls_idx]
            ax.plot(fake[:, 0], label='Ch0', linewidth=1)
            ax.plot(fake[:, 1], label='Ch1', linewidth=1, alpha=0.7)
            ax.axvline(x=100, color='r', linestyle='--', alpha=0.5)
            ax.set_ylim([-1.1, 1.1])
            ax.grid(True, alpha=0.3)
            if j == 0:
                ax.set_ylabel(f"{CLASSES_ORDER[cls_idx]}\nPre:{rr_vals[0]:.2f}s", fontsize=10, fontweight='bold')
            ax.tick_params(labelsize=7)

    plt.suptitle(f"Epoch {epoch} - synthetic beats per class (R-R in seconds)")
    plt.tight_layout()
    plt.savefig(os.path.join(CKPT_DIR, f"samples_e{epoch:03d}.png"), dpi=80)
    plt.close()


def diagnostic_per_class(generator, n=200):
    print(f"\n  Per-class diagnostics (n={n}), R-R in seconds:")
    print(f"  {'Class':<8}{'DC':>10}{'IsoStd':>10}{'PeakPos':>10} | Pre/Post/Loc RR [s]")
    for cls_idx, cls_name in enumerate(CLASSES_ORDER):
        z = tf.random.normal([n, LATENT_DIM])
        labels = tf.one_hot([cls_idx]*n, NUM_CLASSES)
        fake_signal, fake_rr = generator([z, labels], training=False)
        fake = fake_signal.numpy()
        rr_vals = denorm_rr(fake_rr.numpy())
        dc = np.abs(fake.mean(axis=1)).mean()
        iso_std = np.std(fake[:, :30, 0])
        peak_pos = int(np.argmax(np.abs(fake[:, 80:130, 0]).mean(axis=0)) + 80)
        pre, post, loc = rr_vals[:, 0].mean(), rr_vals[:, 1].mean(), rr_vals[:, 2].mean()
        print(f"  {cls_name:<8}{dc:>10.4f}{iso_std:>10.4f}{peak_pos:>10d} | [{pre:.2f}, {post:.2f}, {loc:.2f}]")


# ============================================
# TRAIN
# ============================================
def train():
    ds = load_dataset(TFRECORD_PATH)

    print("[*] Dataset sanity check...")
    sig_batch, rr_batch, lbl_batch = next(iter(ds))
    print(f"    Signal: {sig_batch.shape}, range [{tf.reduce_min(sig_batch):.3f}, {tf.reduce_max(sig_batch):.3f}]")
    print(f"    RR (norm): {rr_batch.shape}, mean={tf.reduce_mean(rr_batch):.3f}, std={tf.math.reduce_std(rr_batch):.3f}")
    print(f"    Labels: {lbl_batch.shape}")

    print("\n[*] Building models...")
    generator = define_generator()
    critic = define_critic()
    print(f"    Generator params: {generator.count_params():,}")
    print(f"    Critic params:    {critic.count_params():,}")

    g_opt = Adam(1e-4, beta_1=0.0, beta_2=0.9)
    c_opt = Adam(1e-4, beta_1=0.0, beta_2=0.9)

    os.makedirs(CKPT_DIR, exist_ok=True)

    try:
        num_batches = tf.data.experimental.cardinality(ds).numpy()
        if num_batches < 0:
            raise ValueError()
    except Exception:
        num_batches = sum(1 for _ in ds)

    print(f"\n[*] Starting training: {num_batches} batches/epoch, {EPOCHS} epochs")

    # cond_w as a Variable: avoids an XLA retrace when the value changes every epoch
    cond_w = tf.Variable(0.0, dtype=tf.float32, trainable=False)

    for epoch in range(1, EPOCHS + 1):
        # Transitional conditioning: cond_w grows linearly 0->1 during the warm-up
        cond_w.assign(min(1.0, epoch / float(COND_WARMUP_EPOCHS)))

        pbar = tqdm(total=num_batches, desc=f"Epoch {epoch}/{EPOCHS}", leave=True)
        c_losses, g_losses, w_ests = [], [], []
        g_specs, g_bounds, g_dcs, g_notches, g_rrs, g_auxs = [], [], [], [], [], []

        for real_batch, real_rr, real_labels in ds:
            c_loss, g_loss, g_spec, g_bound, g_dc, g_notch, g_rr, g_aux, w_est = train_step(
                real_batch, real_rr, real_labels, generator, critic, g_opt, c_opt, cond_w
            )
            c_losses.append(float(c_loss))
            g_losses.append(float(g_loss))
            g_specs.append(float(g_spec))
            g_bounds.append(float(g_bound))
            g_dcs.append(float(g_dc))
            g_notches.append(float(g_notch))
            g_rrs.append(float(g_rr))
            g_auxs.append(float(g_aux))
            w_ests.append(float(w_est))

            pbar.set_postfix({
                "C": f"{np.mean(c_losses):.2f}",
                "G": f"{np.mean(g_losses):.2f}",
                "W": f"{np.mean(w_ests):.2f}",
                "RR": f"{np.mean(g_rrs):.3f}",
                "AC": f"{np.mean(g_auxs):.3f}",
                "cw": f"{float(cond_w):.2f}",
            })
            pbar.update(1)
        pbar.close()

        print(f"Epoch {epoch:03d} | C={np.mean(c_losses):.3f} G={np.mean(g_losses):.3f} | "
              f"DC={np.mean(g_dcs):.4f} Notch={np.mean(g_notches):.3f} Bound={np.mean(g_bounds):.3f} "
              f"Spec={np.mean(g_specs):.3f} RR={np.mean(g_rrs):.4f} AC={np.mean(g_auxs):.4f} | "
              f"W-Est={np.mean(w_ests):.3f}", flush=True)

        if (epoch <= 20 and epoch % 5 == 0) or (epoch > 20 and epoch % 10 == 0):
            plot_samples_per_class(generator, epoch)
            generator.save_weights(os.path.join(CKPT_DIR, f"gen_e{epoch:03d}.weights.h5"))
            critic.save_weights(os.path.join(CKPT_DIR, f"crit_e{epoch:03d}.weights.h5"))
            diagnostic_per_class(generator, n=100)

    plot_samples_per_class(generator, EPOCHS)
    generator.save_weights(os.path.join(CKPT_DIR, "gen_final.weights.h5"))
    critic.save_weights(os.path.join(CKPT_DIR, "crit_final.weights.h5"))
    diagnostic_per_class(generator, n=500)
    print(f"\n[*] Training finished. Weights in {CKPT_DIR}/")


if __name__ == "__main__":
    train()
