# -*- coding: utf-8 -*-
"""
Metryki dystrybucyjne per klasa dla modelu docelowego cGAN V7 (AC_G=1.0).

Liczy, dla KAZDEJ z 8 klas MIT-BIH, porownanie rozkladu sygnalow RZECZYWISTYCH
(ze zbioru treningowego - bo to na nim uczyl sie generator) z SYNTETYCZNYMI
wygenerowanymi przez generator V7:

  1. MMD^2  - Maximum Mean Discrepancy (jadro RBF, multi-scale)
  2. DTW    - srednie Dynamic Time Warping na podprobie par
  3. FD     - odleglosc Frecheta w przestrzeni cech (analogiczna do FID,
              ale na surowych cechach sygnalu: srednia + kowariancja splaszczonego
              sygnalu po redukcji PCA)

NIC NIE JEST ZAKLADANE: skrypt czyta rzeczywisty checkpoint i rzeczywiste tfrecordy.
Jesli ktoras klasa ma malo realnych probek, liczba par DTW jest do niej dostosowana
(raportowana w wyniku), zeby nie zawyzac ani nie zanizac.

Wymaga: tych samych plikow co tstr_eval (train.tfrecord, rr_stats.npz) oraz
checkpointu checkpoints_cgan_v7tun_vect/gen_final.weights.h5

Uruchom z katalogu glownego projektu (tam gdzie cgan_vect_datasets/ i checkpoints_*).
Czas: kilka minut (DTW jest O(n*m) na pare, dlatego liczone na podprobie).
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np
import tensorflow as tf
from scipy.linalg import sqrtm
from collections import defaultdict

# --- proba importu fastdtw; fallback na wlasna implementacje ---
try:
    from scipy.spatial.distance import euclidean
    from fastdtw import fastdtw
    HAVE_FASTDTW = True
except Exception:
    HAVE_FASTDTW = False

from tensorflow.keras import Input, Model
from tensorflow.keras.layers import (
    Dense, Conv1D, LeakyReLU, Concatenate, Reshape, UpSampling1D,
    LayerNormalization, Lambda
)

# ============================================
# KONFIG (zgodny z tstr_eval_vect)
# ============================================
SEQ_LEN = 256
NUM_CHANNELS = 2
NUM_CLASSES = 8
RR_DIM = 3
LATENT_DIM = 128
CLASSES_ORDER = ['N', 'L', 'R', 'A', 'V', 'F', '/', 'f']

CGAN_CKPT = "checkpoints_cgan_v7tun_vect/gen_final.weights.h5"  # MODEL DOCELOWY V7
TRAIN_TFRECORD = "cgan_vect_datasets/train.tfrecord"
RR_STATS_PATH = "cgan_vect_datasets/rr_stats.npz"

N_SYNTH_PER_CLASS = 2000     # ile syntetykow na klase do metryk
MAX_REAL_PER_CLASS = 2000    # cap realnych (zeby porownanie bylo zbalansowane)
DTW_PAIRS = 300              # liczba losowych par do DTW (kompromis czas/wiarygodnosc)
MMD_SUBSAMPLE = 1000         # podproba do MMD (macierz n x n)
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# ============================================
# RR stats + parse
# ============================================
_d = np.load(RR_STATS_PATH)
RR_MEAN = _d["mean"].astype(np.float32)
RR_STD = _d["std"].astype(np.float32)
RR_MEAN_TF = tf.constant(RR_MEAN, dtype=tf.float32)
RR_STD_TF = tf.constant(RR_STD, dtype=tf.float32)

def parse_example(example_proto):
    fd = {
        'signal': tf.io.FixedLenFeature([SEQ_LEN * NUM_CHANNELS], dtype=tf.float32),
        'label':  tf.io.FixedLenFeature([8], dtype=tf.float32),
        'rr_features': tf.io.FixedLenFeature([RR_DIM], dtype=tf.float32),
    }
    ex = tf.io.parse_single_example(example_proto, fd)
    signal = tf.reshape(ex['signal'], (SEQ_LEN, NUM_CHANNELS))
    rr = (ex['rr_features'] - RR_MEAN_TF) / RR_STD_TF
    return signal, rr, ex['label']

def load_real_by_class(path):
    ds = tf.data.TFRecordDataset(path).map(parse_example)
    by_class = defaultdict(list)
    for sig, rr, lbl in ds.as_numpy_iterator():
        by_class[int(np.argmax(lbl))].append(sig)
    out = {}
    for c in range(NUM_CLASSES):
        arr = np.array(by_class[c], dtype=np.float32) if by_class[c] else np.zeros((0, SEQ_LEN, NUM_CHANNELS), np.float32)
        if len(arr) > MAX_REAL_PER_CLASS:
            idx = np.random.choice(len(arr), MAX_REAL_PER_CLASS, replace=False)
            arr = arr[idx]
        out[c] = arr
    return out

# ============================================
# GENERATOR V7 (z FiLM) - identyczny z train_cgan_vect_v7_tuned
# ============================================
def film_modulation(feat, label, n_filters, name):
    gamma = Dense(n_filters, name=f"{name}_gamma")(label)
    beta = Dense(n_filters, name=f"{name}_beta")(label)
    gamma = Reshape((1, n_filters))(gamma)
    beta = Reshape((1, n_filters))(beta)
    return Lambda(lambda t: t[0] * (1.0 + t[1]) + t[2], name=f"{name}_apply")([feat, gamma, beta])

def define_generator():
    noise_input = Input(shape=(LATENT_DIM,), name="noise")
    label_input = Input(shape=(NUM_CLASSES,), name="label")
    x = Concatenate(name="concat_noise_label")([noise_input, label_input])
    base_steps = SEQ_LEN // 16
    sig = Dense(base_steps * 256)(x)
    sig = LeakyReLU(0.2)(sig)
    sig = Reshape((base_steps, 256))(sig)
    for i, filters in enumerate([256, 128, 64, 32]):
        sig = UpSampling1D(size=2)(sig)
        sig = Conv1D(filters, kernel_size=15, padding="same")(sig)
        sig = LayerNormalization()(sig)
        sig = film_modulation(sig, label_input, filters, name=f"film_{i}")
        sig = LeakyReLU(0.2)(sig)
    sig = Conv1D(16, kernel_size=7, padding="same")(sig)
    sig = LeakyReLU(0.2)(sig)
    out_signal = Conv1D(NUM_CHANNELS, kernel_size=5, padding="same",
                        activation="tanh", name="out_signal")(sig)
    rr = Dense(64)(x)
    rr = LeakyReLU(0.2)(rr)
    rr = Dense(32)(rr)
    rr = LeakyReLU(0.2)(rr)
    out_rr = Dense(RR_DIM, activation="linear", name="out_rr_features")(rr)
    return Model([noise_input, label_input], [out_signal, out_rr], name="Generator")

def gen_synth_for_class(generator, cls_idx, n):
    out = []
    done = 0
    while done < n:
        bs = min(256, n - done)
        z = tf.random.normal([bs, LATENT_DIM])
        label = tf.one_hot([cls_idx] * bs, NUM_CLASSES)
        fake_sig, _ = generator([z, label], training=False)
        out.append(fake_sig.numpy())
        done += bs
    return np.concatenate(out, axis=0).astype(np.float32)

# ============================================
# METRYKI
# ============================================
def flatten_sig(x):
    # (N, 256, 2) -> (N, 512)
    return x.reshape(x.shape[0], -1)

def mmd2_rbf(X, Y, gammas=(0.5, 1.0, 2.0, 4.0, 8.0)):
    """MMD^2 z sumą jąder RBF o wielu skalach. X,Y: (n, d)."""
    n, m = len(X), len(Y)
    if n > MMD_SUBSAMPLE:
        X = X[np.random.choice(n, MMD_SUBSAMPLE, replace=False)]
    if m > MMD_SUBSAMPLE:
        Y = Y[np.random.choice(m, MMD_SUBSAMPLE, replace=False)]
    def kxy(A, B):
        aa = np.sum(A*A, 1)[:, None]
        bb = np.sum(B*B, 1)[None, :]
        d2 = aa + bb - 2.0 * (A @ B.T)
        d2 = np.maximum(d2, 0.0)
        # mediana jako skala bazowa
        med = np.median(d2[d2 > 0]) + 1e-8
        k = np.zeros_like(d2)
        for g in gammas:
            k += np.exp(-d2 / (g * med))
        return k / len(gammas)
    Kxx = kxy(X, X); Kyy = kxy(Y, Y); Kxy = kxy(X, Y)
    nx, ny = len(X), len(Y)
    # estymator nieobciazony (bez przekatnej)
    sxx = (Kxx.sum() - np.trace(Kxx)) / (nx * (nx - 1))
    syy = (Kyy.sum() - np.trace(Kyy)) / (ny * (ny - 1))
    sxy = Kxy.mean()
    return float(sxx + syy - 2.0 * sxy)

def frechet_distance(X, Y, pca_dim=50):
    """Odleglosc Frecheta na cechach: splaszczony sygnal -> PCA -> mean+cov."""
    from sklearn.decomposition import PCA
    Z = np.concatenate([X, Y], axis=0)
    d = min(pca_dim, Z.shape[1], Z.shape[0]-1)
    p = PCA(n_components=d, random_state=RANDOM_SEED).fit(Z)
    Xp, Yp = p.transform(X), p.transform(Y)
    mu1, mu2 = Xp.mean(0), Yp.mean(0)
    c1 = np.cov(Xp, rowvar=False); c2 = np.cov(Yp, rowvar=False)
    diff = mu1 - mu2
    covmean = sqrtm(c1 @ c2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(c1 + c2 - 2.0 * covmean))

def dtw_dist(a, b):
    """DTW na kanale 0 (MLII). a,b: (256,2)."""
    sa, sb = a[:, 0], b[:, 0]
    if HAVE_FASTDTW:
        dist, _ = fastdtw(sa, sb, dist=euclidean)
        return dist
    # fallback: klasyczny DTW O(nm) z oknem Sakoe-Chiba
    n, m = len(sa), len(sb)
    w = max(20, abs(n - m) + 1)
    D = np.full((n+1, m+1), np.inf); D[0, 0] = 0.0
    for i in range(1, n+1):
        jlo, jhi = max(1, i-w), min(m, i+w)
        for j in range(jlo, jhi+1):
            c = abs(sa[i-1] - sb[j-1])
            D[i, j] = c + min(D[i-1, j], D[i, j-1], D[i-1, j-1])
    return float(D[n, m])

def mean_dtw(real, synth, n_pairs=DTW_PAIRS):
    if len(real) == 0 or len(synth) == 0:
        return float('nan'), 0
    k = min(n_pairs, len(real), len(synth))
    ri = np.random.choice(len(real), k, replace=False)
    si = np.random.choice(len(synth), k, replace=False)
    ds = [dtw_dist(real[i], synth[j]) for i, j in zip(ri, si)]
    return float(np.mean(ds)), k

# ============================================
# MAIN
# ============================================
def main():
    for p in [CGAN_CKPT, TRAIN_TFRECORD, RR_STATS_PATH]:
        if not os.path.exists(p):
            print(f"[BLAD] Brak pliku: {p}")
            return

    print(f"[*] RR stats: mean={RR_MEAN}, std={RR_STD}")
    print(f"[*] Wczytuje realne (train) per klasa z {TRAIN_TFRECORD} ...")
    real = load_real_by_class(TRAIN_TFRECORD)

    print(f"[*] Laduje generator V7 z {CGAN_CKPT} ...")
    gen = define_generator()
    gen.load_weights(CGAN_CKPT)

    if not HAVE_FASTDTW:
        print("[i] fastdtw niedostepny - uzywam wlasnego DTW z oknem (wolniejsze, ale dziala)")

    print("\n" + "="*78)
    print("  METRYKI DYSTRYBUCYJNE PER KLASA (real-train vs synth-V7)")
    print("="*78)
    print(f"{'Klasa':<6}{'n_real':>8}{'n_synth':>9}{'MMD^2':>12}{'Frechet':>12}{'DTW(mean)':>12}{'DTW_par':>9}")
    print("-"*78)

    rows = []
    for c in range(NUM_CLASSES):
        R = real[c]
        n_real = len(R)
        if n_real < 10:
            print(f"{CLASSES_ORDER[c]:<6}{n_real:>8}  -- za malo realnych probek, pomijam --")
            rows.append((CLASSES_ORDER[c], n_real, 0, float('nan'), float('nan'), float('nan')))
            continue
        S = gen_synth_for_class(gen, c, N_SYNTH_PER_CLASS)
        Rf, Sf = flatten_sig(R), flatten_sig(S)
        mmd = mmd2_rbf(Rf, Sf)
        fd = frechet_distance(Rf, Sf)
        dtw, npairs = mean_dtw(R, S)
        print(f"{CLASSES_ORDER[c]:<6}{n_real:>8}{len(S):>9}{mmd:>12.5f}{fd:>12.3f}{dtw:>12.3f}{npairs:>9}")
        rows.append((CLASSES_ORDER[c], n_real, len(S), mmd, fd, dtw))

    print("-"*78)
    print("\n[*] Interpretacja:")
    print("    MMD^2 blizej 0 = rozklady blizsze. Frechet nizej = lepiej.")
    print("    DTW nizej = ksztalt syntetykow blizszy realnym.")
    print("    Porownuj MIEDZY klasami: wysoki MMD/Frechet dla danej klasy")
    print("    sygnalizuje slabsze pokrycie jej rozkladu (sp. z TSTR F1).")

    # zapis do CSV do tabeli w pracy
    out_csv = "metryki_dystrybucyjne_per_klasa.csv"
    with open(out_csv, "w") as f:
        f.write("klasa,n_real,n_synth,mmd2,frechet,dtw_mean\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]},{r[2]},{r[3]:.6f},{r[4]:.4f},{r[5]:.4f}\n")
    print(f"\n[*] Zapisano: {out_csv}")

if __name__ == "__main__":
    main()
