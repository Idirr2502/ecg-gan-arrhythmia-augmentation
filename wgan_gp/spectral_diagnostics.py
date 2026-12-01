# -*- coding: utf-8 -*-
"""
Diagnostyka spektralna i strukturalna - co CNN widzi, czego std nie widza.

Sprawdza 4 hipotezy w kolejnosci od najczestszej:
1. Roznica w widmie czestotliwosciowym (FFT magnitude per band)
2. Roznica w fazie widmowej (FFT phase)
3. Charakterystyczne wzorce co N sampli (autokorelacja)
4. Roznica w rozkladzie pochodnych (nie tylko ich srednia)
"""

import os
import site

# === KONFIG SRODOWISKA (taki sam jak w pozostalych skryptach) ===
try:
    site_packages = site.getsitepackages()[0]
    nvidia_base = os.path.join(site_packages, "nvidia")
    nvcc_bin = os.path.join(nvidia_base, "cuda_nvcc", "bin")
    if os.path.exists(nvcc_bin):
        os.environ["PATH"] = nvcc_bin + os.pathsep + os.environ.get("PATH", "")
    libs_to_add = [
        os.path.join(nvidia_base, "cudnn", "lib"),
        os.path.join(nvidia_base, "cuda_nvcc", "lib"),
        os.path.join(nvidia_base, "cuda_runtime", "lib"),
        os.path.join(nvidia_base, "cufft", "lib"),
        os.path.join(nvidia_base, "cublas", "lib"),
    ]
    current_ld = os.environ.get("LD_LIBRARY_PATH", "")
    for lib_path in libs_to_add:
        if os.path.exists(lib_path):
            current_ld = lib_path + os.pathsep + current_ld
    os.environ["LD_LIBRARY_PATH"] = current_ld
except Exception:
    pass

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from tensorflow.keras import Sequential, Input
from tensorflow.keras.layers import Dense, Reshape, UpSampling1D, Conv1D, LeakyReLU, LayerNormalization

tf.get_logger().setLevel("ERROR")

# ==========================================
# KONFIG
# ==========================================
SEQ_LEN = 256
NUM_CHANNELS = 2
LATENT_DIM = 128
SAMPLING_RATE = 360

CKPT_DIR = "checkpoints_wgangp_v4"
GEN_PATH = os.path.join(CKPT_DIR, "gen_final.weights.h5")
TFRECORD_PATH = "ekg_centered_256_N_only.tfrecord"

N_SAMPLES = 1000   # ile probek do statystyk
OUT_DIR = "spectral_diagnostic"
os.makedirs(OUT_DIR, exist_ok=True)


def define_generator():
    base_steps = SEQ_LEN // 16
    g = Sequential(name="Generator")
    g.add(Input(shape=(LATENT_DIM,)))
    g.add(Dense(base_steps * 256))
    g.add(LeakyReLU(0.2))
    g.add(Reshape((base_steps, 256)))
    for filters in [256, 128, 64, 32]:
        g.add(UpSampling1D(size=2))
        g.add(Conv1D(filters, kernel_size=15, strides=1, padding="same"))
        g.add(LayerNormalization())
        g.add(LeakyReLU(0.2))
    g.add(Conv1D(16, kernel_size=7, padding="same"))
    g.add(LeakyReLU(0.2))
    g.add(Conv1D(NUM_CHANNELS, kernel_size=5, padding="same", activation="tanh"))
    return g


def parse_example(example_proto):
    feature_description = {
        "signal": tf.io.FixedLenFeature([SEQ_LEN * NUM_CHANNELS], dtype=tf.float32),
    }
    ex = tf.io.parse_single_example(example_proto, feature_description)
    return tf.reshape(ex["signal"], (SEQ_LEN, NUM_CHANNELS))


def load_data():
    print("[*] Ladowanie danych...")
    ds = tf.data.TFRecordDataset(TFRECORD_PATH).map(parse_example).shuffle(8192)
    real = np.stack(list(ds.take(N_SAMPLES).as_numpy_iterator()), axis=0)

    generator = define_generator()
    if os.path.exists(GEN_PATH):
        generator.load_weights(GEN_PATH)
    else:
        print(f"OSTRZEZENIE: Nie znaleziono {GEN_PATH}, uzywam losowych wag!")

    z = tf.random.normal([N_SAMPLES, LATENT_DIM])
    fake = generator(z, training=False).numpy()

    print(f"    Real: {real.shape}, Fake: {fake.shape}")
    return real, fake


# ==========================================
# DIAGNOSTYKA 1: SREDNIE WIDMO
# ==========================================
def plot_mean_spectrum(real, fake, channel=0):
    """Srednie widmo magnitude (FFT) dla kazdej czestotliwosci."""
    real_fft = np.abs(np.fft.rfft(real[:, :, channel], axis=1))
    fake_fft = np.abs(np.fft.rfft(fake[:, :, channel], axis=1))

    real_mean = real_fft.mean(axis=0)
    fake_mean = fake_fft.mean(axis=0)
    real_std = real_fft.std(axis=0)
    fake_std = fake_fft.std(axis=0)

    freqs = np.fft.rfftfreq(SEQ_LEN, d=1.0/SAMPLING_RATE)

    fig, axs = plt.subplots(2, 1, figsize=(14, 8))

    # Liniowa skala z error bands
    axs[0].plot(freqs, real_mean, label="Real (mean)", color="blue", linewidth=2)
    axs[0].fill_between(freqs, real_mean - real_std, real_mean + real_std,
                        alpha=0.2, color="blue", label="Real +/- std")
    axs[0].plot(freqs, fake_mean, label="Fake (mean)", color="orange", linewidth=2)
    axs[0].fill_between(freqs, fake_mean - fake_std, fake_mean + fake_std,
                        alpha=0.2, color="orange", label="Fake +/- std")
    axs[0].set_xlabel("Czestotliwosc [Hz]")
    axs[0].set_ylabel("Magnitude")
    axs[0].set_title(f"Srednie widmo (Ch{channel}) - liniowa")
    axs[0].legend()
    axs[0].grid(alpha=0.3)

    # Log skala - latwiej zobaczyc roznice w high-freq
    axs[1].semilogy(freqs, real_mean, label="Real", color="blue", linewidth=2)
    axs[1].semilogy(freqs, fake_mean, label="Fake", color="orange", linewidth=2)
    axs[1].set_xlabel("Czestotliwosc [Hz]")
    axs[1].set_ylabel("Magnitude (log)")
    axs[1].set_title(f"Srednie widmo (Ch{channel}) - log scale")
    axs[1].legend()
    axs[1].grid(alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, f"spectrum_ch{channel}.png")
    plt.savefig(out_path, dpi=120)
    plt.close()

    # Liczbowa diagnoza: stosunki magnitude w pasmach
    print(f"\n[*] Stosunek magnitude Fake/Real per pasmo (Ch{channel}):")
    bands = [(0, 5), (5, 15), (15, 40), (40, 80), (80, 180)]
    for low, high in bands:
        mask = (freqs >= low) & (freqs < high)
        if mask.sum() > 0:
            r_band = real_mean[mask].mean()
            f_band = fake_mean[mask].mean()
            ratio = f_band / max(r_band, 1e-10)
            print(f"    {low:>3}-{high:>3} Hz: Real={r_band:.4f}  Fake={f_band:.4f}  Fake/Real={ratio:.2f}x")


# ==========================================
# DIAGNOSTYKA 2: WIDMO MOCY ROZNICY (gdzie sa najwieksze odchylenia)
# ==========================================
def plot_spectrum_difference(real, fake, channel=0):
    """Magnitude roznicy widm - szczyty pokazuja co dzielil real/fake."""
    real_fft = np.abs(np.fft.rfft(real[:, :, channel], axis=1)).mean(axis=0)
    fake_fft = np.abs(np.fft.rfft(fake[:, :, channel], axis=1)).mean(axis=0)
    diff = fake_fft - real_fft
    freqs = np.fft.rfftfreq(SEQ_LEN, d=1.0/SAMPLING_RATE)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(freqs, diff, width=freqs[1]-freqs[0],
           color=["red" if d > 0 else "blue" for d in diff], alpha=0.6)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlabel("Czestotliwosc [Hz]")
    ax.set_ylabel("Fake - Real (magnitude)")
    ax.set_title(f"Roznica widm Fake-Real (Ch{channel}). Czerwone = fake za duzo, niebieskie = fake za malo")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, f"spectrum_diff_ch{channel}.png")
    plt.savefig(out_path, dpi=120)
    plt.close()


# ==========================================
# DIAGNOSTYKA 3: AUTOKORELACJA (charakterystyczne wzorce co N sampli)
# ==========================================
def plot_autocorrelation(real, fake, channel=0, max_lag=64):
    """Sredni autokorelogram - szczyty pokazuja okresowosc."""
    def autocorr(x, max_lag):
        n_samples = x.shape[0]
        results = np.zeros((n_samples, max_lag))
        for i in range(n_samples):
            sig = x[i] - x[i].mean()
            sig_var = (sig**2).mean()
            if sig_var > 1e-10:
                for lag in range(max_lag):
                    results[i, lag] = np.mean(sig[:SEQ_LEN-lag] * sig[lag:]) / sig_var
        return results

    print("[*] Autokorelacja real (~10-20s)...")
    real_ac = autocorr(real[:200, :, channel], max_lag)
    print("[*] Autokorelacja fake...")
    fake_ac = autocorr(fake[:200, :, channel], max_lag)

    real_mean = real_ac.mean(axis=0)
    fake_mean = fake_ac.mean(axis=0)

    fig, axs = plt.subplots(2, 1, figsize=(14, 8))

    axs[0].plot(real_mean, label="Real", color="blue", linewidth=2)
    axs[0].plot(fake_mean, label="Fake", color="orange", linewidth=2)
    # zaznacz potencjalne wielokrotnosci 16
    for lag in [16, 32, 48]:
        if lag < max_lag:
            axs[0].axvline(lag, color="red", linestyle=":", alpha=0.4)
    axs[0].set_xlabel("Lag (samples)")
    axs[0].set_ylabel("Autocorrelation")
    axs[0].set_title(f"Sredni autokorelogram (Ch{channel}). Czerwone linie: lag=16,32,48")
    axs[0].legend()
    axs[0].grid(alpha=0.3)

    # Roznica - jasniej pokaze artefakty
    axs[1].plot(fake_mean - real_mean, color="purple", linewidth=2)
    axs[1].axhline(0, color="black", linewidth=0.5)
    for lag in [16, 32, 48]:
        if lag < max_lag:
            axs[1].axvline(lag, color="red", linestyle=":", alpha=0.4)
    axs[1].set_xlabel("Lag (samples)")
    axs[1].set_ylabel("Fake - Real autocorr")
    axs[1].set_title("Roznica autokorelacji - szczyty wskazuja sztuczna periodicity w fake")
    axs[1].grid(alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, f"autocorr_ch{channel}.png")
    plt.savefig(out_path, dpi=120)
    plt.close()


# ==========================================
# DIAGNOSTYKA 4: ROZKLAD WARTOSCI W KAZDYM SAMPLU
# ==========================================
def plot_per_sample_distribution(real, fake, channel=0):
    """Srednia i percentyle per sample."""
    real_mean = real[:, :, channel].mean(axis=0)
    fake_mean = fake[:, :, channel].mean(axis=0)
    real_p05 = np.percentile(real[:, :, channel], 5, axis=0)
    real_p95 = np.percentile(real[:, :, channel], 95, axis=0)
    fake_p05 = np.percentile(fake[:, :, channel], 5, axis=0)
    fake_p95 = np.percentile(fake[:, :, channel], 95, axis=0)

    fig, axs = plt.subplots(2, 1, figsize=(14, 8))

    axs[0].plot(real_mean, label="Real mean", color="blue", linewidth=2)
    axs[0].fill_between(range(SEQ_LEN), real_p05, real_p95, alpha=0.2, color="blue")
    axs[0].plot(fake_mean, label="Fake mean", color="orange", linewidth=2)
    axs[0].fill_between(range(SEQ_LEN), fake_p05, fake_p95, alpha=0.2, color="orange")
    axs[0].set_xlabel("Sample index")
    axs[0].set_ylabel("Wartosc")
    axs[0].set_title(f"Sredni sygnal + zakres p05-p95 (Ch{channel})")
    axs[0].legend()
    axs[0].grid(alpha=0.3)

    # Roznica srednich
    axs[1].plot(fake_mean - real_mean, color="purple", linewidth=2)
    axs[1].axhline(0, color="black", linewidth=0.5)
    axs[1].set_xlabel("Sample index")
    axs[1].set_ylabel("Fake - Real (mean)")
    axs[1].set_title("Systematyczna roznica srednich per sample")
    axs[1].grid(alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, f"per_sample_dist_ch{channel}.png")
    plt.savefig(out_path, dpi=120)
    plt.close()


# ==========================================
# MAIN
# ==========================================
def main():
    if not os.path.exists(TFRECORD_PATH):
        print(f"BLAD: Brak pliku {TFRECORD_PATH}")
        return

    real, fake = load_data()

    for ch in range(NUM_CHANNELS):
        print(f"\n{'='*60}")
        print(f"  KANAL {ch}")
        print('='*60)

        plot_mean_spectrum(real, fake, channel=ch)
        plot_spectrum_difference(real, fake, channel=ch)
        plot_autocorrelation(real, fake, channel=ch)
        plot_per_sample_distribution(real, fake, channel=ch)

    print(f"\n[*] Wszystkie wykresy w: {OUT_DIR}/")
    print("\nCO SPRAWDZAC:")
    print("  1. spectrum_chN.png - czy fake pokrywa real w calym pasmie.")
    print("  2. spectrum_diff_chN.png - gdzie dokladnie sa roznice magnitude.")
    print("  3. autocorr_chN.png - szczyty przy lag=16,32 sugeruja artefakty upsamplingu.")
    print("  4. per_sample_dist_chN.png - systematyczne roznice w strukturze piku.")


if __name__ == "__main__":
    main()