# -*- coding: utf-8 -*-
"""
WGAN-GP V5 - PELNY RETRENING OD ZERA z dwoma duzymi zmianami:

  1. Self-Attention w generatorze
     Multi-Head Self-Attention po blokach upsamplujacych. Pozwala generatorowi
     modelowac dlugozakresowe zaleznosci w sygnale - adresuje 'deep fingerprint'
     problem gdzie generator mial systematyczne odchylenia ksztaltu Q-R-S-T mimo
     poprawnej lokalnej morfologii.
     Inspiracja: SAGAN (Zhang et al. 2018).

  2. Feature Matching Loss w generatorze
     Critic zwraca teraz (logit, feature_map). Generator dodatkowo minimalizuje
     roznice srednich aktywacji w feature mapie critic'a dla real vs fake.
     Inspiracja: Improved Techniques for Training GANs (Salimans 2016).

Zachowujemy z V2/V3/V4: multi-scale critic, boundary loss, spectral loss,
DC loss, notch loss. Architektura wokol attention - ta sama.
"""

import os
import sys
import site

# ==========================================
# 1. KONFIGURACJA SRODOWISKA (ptxas fix)
# ==========================================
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
    print(f"[Warning] Nie udalo sie automatycznie skonfigurowac sciezek NVIDIA: {e}")

# ==========================================
# 2. IMPORTY
# ==========================================
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np
import tensorflow as tf

tf.config.optimizer.set_jit(True) 
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from tensorflow.keras.models import Model 
from tensorflow.keras import Sequential, Input
from tensorflow.keras.layers import (
    Dense, Reshape, UpSampling1D, Conv1D, Flatten, LeakyReLU,
    LayerNormalization, Dropout, Concatenate, MultiHeadAttention, Add
)
from tensorflow.keras.optimizers import Adam
from tqdm import tqdm

tf.get_logger().setLevel("ERROR")

# ========= KONFIG =========
SEQ_LEN = 256
NUM_CHANNELS = 2
LATENT_DIM = 128
BATCH_SIZE = 128
EPOCHS = 120
CRITIC_STEPS = 5
GP_LAMBDA = 10.0
SPECTRAL_LAMBDA = 1.0
BOUNDARY_LAMBDA = 1.0
DC_LAMBDA = 5.0
NOTCH_LAMBDA = 3.0
FM_LAMBDA = 10.0             # [V5] NOWE - waga feature matching loss

SAMPLING_RATE = 360
NOTCH_IDX_LOW = int(48 * SEQ_LEN / SAMPLING_RATE)
NOTCH_IDX_HIGH = int(62 * SEQ_LEN / SAMPLING_RATE)

# [V5] Self-attention config
ATTN_HEADS = 4               # liczba glowic w MultiHeadAttention
ATTN_KEY_DIM = 32            # wymiar klucza/wartosci per glowica

TFRECORD_PATH = "ekg_centered_256_N_only.tfrecord"
CKPT_DIR = "checkpoints_wgangp_v5"

# ========= DATASET =========
def parse_example(example_proto):
    feature_description = {
        "signal": tf.io.FixedLenFeature([SEQ_LEN * NUM_CHANNELS], dtype=tf.float32),
    }
    ex = tf.io.parse_single_example(example_proto, feature_description)
    return tf.reshape(ex["signal"], (SEQ_LEN, NUM_CHANNELS))

def load_dataset(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Nie znaleziono pliku: {path}")
    ds = tf.data.TFRecordDataset(path)
    ds = ds.map(parse_example, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.shuffle(8192)
    ds = ds.batch(BATCH_SIZE, drop_remainder=True)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds

# ========= MODELE =========

def attention_block(x, name="attn"):
    """[V5] Self-attention z residual connection.
    
    x ma ksztalt [batch, time, channels].
    MultiHeadAttention w Keras pracuje natywnie na sekwencjach 1D.
    """
    # Pre-norm + attention
    x_norm = LayerNormalization(name=f"{name}_norm")(x)
    attn = MultiHeadAttention(
        num_heads=ATTN_HEADS,
        key_dim=ATTN_KEY_DIM,
        name=f"{name}_mha"
    )(x_norm, x_norm)  # query=key=value=x_norm (self-attention)
    return Add(name=f"{name}_add")([x, attn])  # residual


def define_generator():
    """[V5] Generator z self-attention po srodkowym bloku upsamplingu.
    
    Self-attention dodajemy gdy sygnal ma juz wystarczajaco dluga sekwencje
    (po 2 blokach upsampling = 64 kroki) zeby attention mial co modelowac,
    ale przed pelna rozdzielczoscia (256) zeby koszt obliczeniowy byl OK.
    """
    base_steps = SEQ_LEN // 16   # = 16
    
    inp = Input(shape=(LATENT_DIM,))
    x = Dense(base_steps * 256)(inp)
    x = LeakyReLU(0.2)(x)
    x = Reshape((base_steps, 256))(x)  # (16, 256)

    # Blok 1: 16 -> 32
    x = UpSampling1D(size=2)(x)
    x = Conv1D(256, kernel_size=15, padding="same")(x)
    x = LayerNormalization()(x)
    x = LeakyReLU(0.2)(x)

    # Blok 2: 32 -> 64
    x = UpSampling1D(size=2)(x)
    x = Conv1D(128, kernel_size=15, padding="same")(x)
    x = LayerNormalization()(x)
    x = LeakyReLU(0.2)(x)

    # [V5] SELF-ATTENTION przy rozdzielczosci 64x128
    # 64 punkty czasowe to 'najmniejszy' sensowny attention - widzi globalna strukture
    # ale jeszcze nie jest za drogie pamieciowo
    x = attention_block(x, name="g_attn1")

    # Blok 3: 64 -> 128
    x = UpSampling1D(size=2)(x)
    x = Conv1D(64, kernel_size=15, padding="same")(x)
    x = LayerNormalization()(x)
    x = LeakyReLU(0.2)(x)

    # Blok 4: 128 -> 256
    x = UpSampling1D(size=2)(x)
    x = Conv1D(32, kernel_size=15, padding="same")(x)
    x = LayerNormalization()(x)
    x = LeakyReLU(0.2)(x)
    
    # [V5] Drugi attention block przy pelnej rozdzielczosci (256x32)
    # Tu attention modeluje 'ostateczne' korelacje miedzy pozycjami
    x = attention_block(x, name="g_attn2")

    # Wyg³adzenie
    x = Conv1D(16, kernel_size=7, padding="same")(x)
    x = LeakyReLU(0.2)(x)
    out = Conv1D(NUM_CHANNELS, kernel_size=5, padding="same", activation="tanh")(x)
    
    return Model(inp, out, name="Generator")


def define_critic():
    """[V5] Multi-scale critic ZWRACAJACY TEZ FEATURE MAP.
    
    Drugi output (features) sluzy do feature matching loss w generatorze.
    Wybieramy aktywacje przed Concatenate - to 'srodkowa' reprezentacja,
    nie za niska, nie za wysoka.
    """
    inp = Input(shape=(SEQ_LEN, NUM_CHANNELS))
    
    branches = []
    for k in [5, 9, 15]:
        x = inp
        for filters in [64, 128, 256]:
            x = Conv1D(filters, kernel_size=k, strides=2, padding="same")(x)
            x = LayerNormalization()(x)
            x = LeakyReLU(0.2)(x)
            x = Dropout(0.2)(x)
        branches.append(Flatten()(x))
    
    # [V5] Feature map - srednie aktywacje wszystkich galezi
    features = Concatenate(name="critic_features")(branches)
    
    # Glowica klasyfikacyjna
    x = Dense(256)(features)
    x = LayerNormalization()(x)
    x = LeakyReLU(0.2)(x)
    logit = Dense(1, name="critic_logit")(x)
    
    # [V5] Dwa wyjscia: logit (jak wczesniej) + features (do FM loss)
    return Model(inp, [logit, features], name="Critic")

# ========= STRATY =========
def spectral_loss(real, fake):
    real_fft = tf.abs(tf.signal.rfft(tf.transpose(real, [0, 2, 1])))
    fake_fft = tf.abs(tf.signal.rfft(tf.transpose(fake, [0, 2, 1])))
    real_log = tf.math.log(real_fft + 1e-6)
    fake_log = tf.math.log(fake_fft + 1e-6)
    return tf.reduce_mean(tf.abs(real_log - fake_log))

def boundary_loss(fake, n_boundary=25):
    left = fake[:, :n_boundary, :]
    right = fake[:, -n_boundary:, :]
    return tf.reduce_mean(tf.abs(left)) + tf.reduce_mean(tf.abs(right))

def dc_loss(fake):
    mean_per_sample = tf.reduce_mean(fake, axis=1)
    return tf.reduce_mean(tf.abs(mean_per_sample))

def notch_match_loss(real, fake):
    real_fft = tf.abs(tf.signal.rfft(tf.transpose(real, [0, 2, 1])))
    fake_fft = tf.abs(tf.signal.rfft(tf.transpose(fake, [0, 2, 1])))
    real_band = real_fft[..., NOTCH_IDX_LOW:NOTCH_IDX_HIGH]
    fake_band = fake_fft[..., NOTCH_IDX_LOW:NOTCH_IDX_HIGH]
    return tf.reduce_mean(tf.abs(real_band - fake_band))

def feature_matching_loss(real_features, fake_features):
    """[V5] Roznica srednich aktywacji feature map critic'a real vs fake.
    
    Klasyczny FM loss z Salimans 2016. Generator ma byc 'taki sam'
    z perspektywy wewnetrznych cech critic'a, nie tylko jego decyzji.
    """
    real_mean = tf.reduce_mean(real_features, axis=0)
    fake_mean = tf.reduce_mean(fake_features, axis=0)
    return tf.reduce_mean(tf.abs(real_mean - fake_mean))


@tf.function(jit_compile=True)
def train_step(real_batch, generator, critic, g_opt, c_opt):
    bs = tf.shape(real_batch)[0]

    # ===== Trening krytyka =====
    for _ in range(CRITIC_STEPS):
        z = tf.random.normal([bs, LATENT_DIM])
        with tf.GradientTape() as tape:
            fake = generator(z, training=True)
            
            # [V5] Critic zwraca (logit, features) - bierzemy logit do straty
            c_real_logit, _ = critic(real_batch, training=True)
            c_fake_logit, _ = critic(fake, training=True)
            
            # Gradient penalty
            alpha = tf.random.uniform([bs, 1, 1], 0.0, 1.0)
            interp = real_batch * alpha + fake * (1.0 - alpha)
            with tf.GradientTape() as gp_tape:
                gp_tape.watch(interp)
                pred_logit, _ = critic(interp, training=True)
            grads = gp_tape.gradient(pred_logit, interp)
            grads = tf.reshape(grads, [bs, -1])
            norm = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=1) + 1e-12)
            gp = tf.reduce_mean((norm - 1.0) ** 2)

            wasserstein_estimate = tf.reduce_mean(c_real_logit) - tf.reduce_mean(c_fake_logit)
            c_loss = -wasserstein_estimate + GP_LAMBDA * gp

        c_grads = tape.gradient(c_loss, critic.trainable_variables)
        c_opt.apply_gradients(zip(c_grads, critic.trainable_variables))

    # ===== Trening generatora =====
    z = tf.random.normal([bs, LATENT_DIM])
    with tf.GradientTape() as tape:
        fake = generator(z, training=True)
        
        # [V5] Bierzemy oba wyjscia critic'a - logit do adv loss, features do FM
        c_fake_logit, fake_features = critic(fake, training=True)
        _, real_features = critic(real_batch, training=True)
        
        g_adv = -tf.reduce_mean(c_fake_logit)
        g_spec = spectral_loss(real_batch, fake)
        g_bound = boundary_loss(fake)
        g_dc = dc_loss(fake)
        g_notch = notch_match_loss(real_batch, fake)
        g_fm = feature_matching_loss(real_features, fake_features)   # [V5]
        
        g_loss = (g_adv 
                  + SPECTRAL_LAMBDA * g_spec 
                  + BOUNDARY_LAMBDA * g_bound
                  + DC_LAMBDA * g_dc 
                  + NOTCH_LAMBDA * g_notch
                  + FM_LAMBDA * g_fm)                                # [V5]

    g_grads = tape.gradient(g_loss, generator.trainable_variables)
    g_opt.apply_gradients(zip(g_grads, generator.trainable_variables))

    return c_loss, g_loss, g_spec, g_bound, g_dc, g_notch, g_fm, wasserstein_estimate

# ========= NARZEDZIA =========
def plot_samples(generator, n=5, title="samples"):
    z = tf.random.normal([n, LATENT_DIM])
    x = generator(z, training=False).numpy()
    fig, axs = plt.subplots(n, 1, figsize=(12, 3*n))
    if n == 1:
        axs = [axs]
    for i in range(n):
        axs[i].plot(x[i, :, 0], label="Ch0", linewidth=1)
        axs[i].plot(x[i, :, 1], label="Ch1", linewidth=1, alpha=0.8)
        axs[i].axvline(x=100, color="r", linestyle="--", alpha=0.6)
        axs[i].set_ylim([-1.1, 1.1])
        axs[i].grid(True)
        axs[i].legend(loc="upper right")
        axs[i].set_title(f"{title} #{i+1}")
    plt.tight_layout()
    filename = f"{title.replace(' ', '_')}.png"
    plt.savefig(os.path.join(CKPT_DIR, filename))
    plt.close()

def diagnostic(generator, real_sample_batch):
    """Pelna diagnostyka - DC, notch, izolinia, T-region."""
    z = tf.random.normal([200, LATENT_DIM])
    fake = generator(z, training=False).numpy()
    real = real_sample_batch[:200].numpy()
    
    # DC, izolinia, T-region
    fake_dc = np.abs(fake.mean(axis=1)).mean()
    real_dc = np.abs(real.mean(axis=1)).mean()
    fake_iso = np.std(fake[:, :30, 0])
    real_iso = np.std(real[:, :30, 0])
    fake_t = np.std(fake[:, 130:200, 0])
    real_t = np.std(real[:, 130:200, 0])
    
    # Notch magnitude
    real_fft = np.abs(np.fft.rfft(real, axis=1)).mean(axis=0)
    fake_fft = np.abs(np.fft.rfft(fake, axis=1)).mean(axis=0)
    real_notch = real_fft[NOTCH_IDX_LOW:NOTCH_IDX_HIGH].mean()
    fake_notch = fake_fft[NOTCH_IDX_LOW:NOTCH_IDX_HIGH].mean()
    
    return {
        'dc': (real_dc, fake_dc),
        'iso': (real_iso, fake_iso),
        't_region': (real_t, fake_t),
        'notch': (real_notch, fake_notch),
    }

def print_diagnostic(diag, label):
    rd, fd = diag['dc']; ri, fi = diag['iso']; rt, ft = diag['t_region']; rn, fn = diag['notch']
    print(f"[V5 DIAG {label}]", flush=True)
    print(f"    DC:        Real={rd:.4f}  Fake={fd:.4f}  ratio={fd/max(rd,1e-6):.2f}x", flush=True)
    print(f"    Iso std:   Real={ri:.4f}  Fake={fi:.4f}  ratio={fi/max(ri,1e-6):.2f}x", flush=True)
    print(f"    T std:     Real={rt:.4f}  Fake={ft:.4f}  ratio={ft/max(rt,1e-6):.2f}x", flush=True)
    print(f"    Notch:     Real={rn:.4f}  Fake={fn:.4f}  ratio={fn/max(rn,1e-6):.2f}x", flush=True)


# ========= TRENING =========
def train():
    ds = load_dataset(TFRECORD_PATH)

    print("[System] Sanity check zakresu danych...")
    sample_batch = next(iter(ds))
    print(f"    Real range: [{tf.reduce_min(sample_batch):.3f}, {tf.reduce_max(sample_batch):.3f}]")

    print("\n[V5] Budowa modelu z self-attention + feature matching...")
    generator = define_generator()
    critic = define_critic()
    
    print(f"\n[V5] Generator params: {generator.count_params():,}")
    print(f"[V5] Critic params:    {critic.count_params():,}")
    print(f"[V5] Self-attention:   {ATTN_HEADS} heads x {ATTN_KEY_DIM} dim @ 64 i 256 krokow")
    print(f"[V5] Straty: ADV + Spec({SPECTRAL_LAMBDA}) + Bound({BOUNDARY_LAMBDA}) + "
          f"DC({DC_LAMBDA}) + Notch({NOTCH_LAMBDA}) + FM({FM_LAMBDA})")
    print(f"[V5] EPOCHS={EPOCHS}, zapisy do {CKPT_DIR}\n")

    g_opt = Adam(1e-4, beta_1=0.0, beta_2=0.9)
    c_opt = Adam(1e-4, beta_1=0.0, beta_2=0.9)

    os.makedirs(CKPT_DIR, exist_ok=True)

    try:
        num_batches = tf.data.experimental.cardinality(ds).numpy()
        if num_batches < 0: raise ValueError()
    except:
        num_batches = sum(1 for _ in ds)

    print(f"Start treningu na: {tf.config.list_physical_devices('GPU')}")
    
    # Stan poczatkowy - powinno byc szumem (model nieuczony)
    print_diagnostic(diagnostic(generator, sample_batch), "START (random init)")

    for epoch in range(1, EPOCHS + 1):
        pbar = tqdm(total=num_batches, desc=f"Epoch {epoch}/{EPOCHS}", leave=True)
        c_losses, g_losses, w_ests = [], [], []
        g_specs, g_bounds, g_dcs, g_notches, g_fms = [], [], [], [], []

        for real_batch in ds:
            c_loss, g_loss, g_spec, g_bound, g_dc, g_notch, g_fm, w_est = train_step(
                real_batch, generator, critic, g_opt, c_opt
            )
            
            c_losses.append(float(c_loss))
            g_losses.append(float(g_loss))
            g_specs.append(float(g_spec))
            g_bounds.append(float(g_bound))
            g_dcs.append(float(g_dc))
            g_notches.append(float(g_notch))
            g_fms.append(float(g_fm))
            w_ests.append(float(w_est))

            pbar.set_postfix({
                "C": f"{np.mean(c_losses):.2f}",
                "G": f"{np.mean(g_losses):.2f}",
                "FM": f"{np.mean(g_fms):.3f}",
                "DC": f"{np.mean(g_dcs):.4f}",
                "Notch": f"{np.mean(g_notches):.3f}",
                "W": f"{np.mean(w_ests):.2f}",
            })
            pbar.update(1)

        pbar.close()

        print(f"Podsumowanie Epoch {epoch:03d} -> "
              f"C: {np.mean(c_losses):.3f} | G: {np.mean(g_losses):.3f} | "
              f"FM: {np.mean(g_fms):.4f} | DC: {np.mean(g_dcs):.4f} | "
              f"Notch: {np.mean(g_notches):.3f} | Bound: {np.mean(g_bounds):.3f} | "
              f"W-Est: {np.mean(w_ests):.3f}", flush=True)

        # Diagnostyka co 10 epok
        if epoch % 10 == 0:
            print_diagnostic(diagnostic(generator, sample_batch), f"e{epoch:03d}")

        # Zapisy: czesciej na poczatku, potem co 10
        if (epoch <= 20 and epoch % 2 == 0) or (epoch > 20 and epoch % 10 == 0):
            plot_samples(generator, n=5, title=f"Epoch {epoch}")
            generator.save_weights(os.path.join(CKPT_DIR, f"gen_e{epoch:03d}.weights.h5"))
            critic.save_weights(os.path.join(CKPT_DIR, f"crit_e{epoch:03d}.weights.h5"))

    # Finalne
    plot_samples(generator, n=5, title="Final")
    generator.save_weights(os.path.join(CKPT_DIR, "gen_final.weights.h5"))
    critic.save_weights(os.path.join(CKPT_DIR, "crit_final.weights.h5"))
    
    print_diagnostic(diagnostic(generator, sample_batch), "FINAL")
    print(f"\n[V5] Zapisano finalne wagi do {CKPT_DIR}/gen_final.weights.h5")
    print(f"[V5] Aby ewaluowac, zmien w cnn_discriminator.py:")
    print(f"     CKPT_DIR = '{CKPT_DIR}'")
    print(f"     GEN_CHECKPOINT = 'gen_final.weights.h5'")


if __name__ == "__main__":
    train()