# -*- coding: utf-8 -*-
import os
import sys
import warnings

# Wylaczenie spamu z NeuroKit2
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf
import neurokit2 as nk
from tensorflow.keras import Sequential, Input
from tensorflow.keras.layers import Dense, Reshape, UpSampling1D, Conv1D, LeakyReLU, LayerNormalization

tf.get_logger().setLevel("ERROR")

# ==========================================
# KONFIGURACJA
# ==========================================
SEQ_LEN = 256
NUM_CHANNELS = 2
LATENT_DIM = 128
CKPT_DIR = "checkpoints_wgangp_v4"
CHECKPOINT_NAME = "gen_final.weights.h5" 
CHECKPOINT_PATH = os.path.join(CKPT_DIR, CHECKPOINT_NAME)
TFRECORD_PATH = "ekg_centered_256_N_only.tfrecord"

N_SAMPLES = 500  

# ==========================================
# GENERATOR I PARSER
# ==========================================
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

# ==========================================
# LEKKA DETEKCJA PEAKOW (R-peaki)
# ==========================================
def _detect_peaks(sig, sr=360):
    cleaned = nk.ecg_clean(sig, sampling_rate=sr)
    _, info = nk.ecg_peaks(cleaned, sampling_rate=sr, correct_artifacts=False)
    return info['ECG_R_Peaks']

# ==========================================
# NARZĘDZIA DO DELINEACJI
# ==========================================
def _has_wave(wave_list):
    """True jesli przynajmniej jedna detekcja jest niepustym indeksem (nie NaN, nie None)"""
    if not wave_list:
        return False
    arr = np.asarray(wave_list, dtype=float)
    return np.any(~np.isnan(arr))

def _wave_detection_rate(wave_list, skip_edges=2):
    """Frakcja niepustych detekcji, opcjonalnie pomijajac brzegowe pobudzenia."""
    if not wave_list:
        return 0.0
    arr = np.asarray(wave_list, dtype=float)
    if len(arr) > 2 * skip_edges:
        arr = arr[skip_edges:-skip_edges]
    if len(arr) == 0:
        return 0.0
    return np.sum(~np.isnan(arr)) / len(arr)

# ==========================================
# DELINEACJA (Załamki P, Q, S, T)
# ==========================================
def delineate_real(ds_path, n=500, sr=360):
    print("   [*] Delineacja Real...")
    ds = tf.data.TFRecordDataset(ds_path).map(parse_example).shuffle(8192)
    beats = list(ds.take(n).as_numpy_iterator())
    
    counts_any = {'P': 0, 'Q': 0, 'S': 0, 'T': 0}
    rates_sum = {'P': 0.0, 'Q': 0.0, 'S': 0.0, 'T': 0.0}
    valid_samples = 0
    first_error_logged = False
    
    for b in beats:
        beat = b[:, 0]
        sig = np.tile(beat, 12) # Rozbieg dla NK wydluzony do 12
        try:
            cleaned = nk.ecg_clean(sig, sampling_rate=sr)
            _, info = nk.ecg_peaks(cleaned, sampling_rate=sr, correct_artifacts=False)
            rpeaks = info['ECG_R_Peaks'] # KLUCZOWY FIX
            _, waves = nk.ecg_delineate(cleaned, rpeaks, sampling_rate=sr, method="dwt")
            
            valid_samples += 1
            for wave_type in ['P', 'Q', 'S', 'T']:
                key = f'ECG_{wave_type}_Peaks'
                if key in waves:
                    if _has_wave(waves[key]):
                        counts_any[wave_type] += 1
                    rates_sum[wave_type] += _wave_detection_rate(waves[key], skip_edges=2)
        except Exception as e:
            if not first_error_logged:
                print(f"      [ERROR sample] {type(e).__name__}: {e}")
                first_error_logged = True
            
    if valid_samples == 0: valid_samples = 1 # Zabezpieczenie
    return {k: v/valid_samples for k, v in counts_any.items()}, {k: v/valid_samples for k, v in rates_sum.items()}

def delineate_fake(generator, n=500, sr=360):
    print("   [*] Delineacja Fake...")
    counts_any = {'P': 0, 'Q': 0, 'S': 0, 'T': 0}
    rates_sum = {'P': 0.0, 'Q': 0.0, 'S': 0.0, 'T': 0.0}
    valid_samples = 0
    first_error_logged = False
    
    for _ in range(n):
        z = tf.random.normal([1, LATENT_DIM])
        beat = generator(z, training=False).numpy()[0, :, 0]
        sig = np.tile(beat, 12) # Wyrownano rozbieg z Real do 12 pobudzen
        try:
            cleaned = nk.ecg_clean(sig, sampling_rate=sr)
            _, info = nk.ecg_peaks(cleaned, sampling_rate=sr, correct_artifacts=False)
            rpeaks = info['ECG_R_Peaks'] # KLUCZOWY FIX
            _, waves = nk.ecg_delineate(cleaned, rpeaks, sampling_rate=sr, method="dwt")
            
            valid_samples += 1
            for wave_type in ['P', 'Q', 'S', 'T']:
                key = f'ECG_{wave_type}_Peaks'
                if key in waves:
                    if _has_wave(waves[key]):
                        counts_any[wave_type] += 1
                    rates_sum[wave_type] += _wave_detection_rate(waves[key], skip_edges=2)
        except Exception as e:
            if not first_error_logged:
                print(f"      [ERROR sample] {type(e).__name__}: {e}")
                first_error_logged = True
            
    if valid_samples == 0: valid_samples = 1 # Zabezpieczenie
    return {k: v/valid_samples for k, v in counts_any.items()}, {k: v/valid_samples for k, v in rates_sum.items()}

# ==========================================
# PODSTAWOWE TESTY DETEKCJI
# ==========================================
def test_real_AA(ds_path, n=500, sr=360):
    print("   [*] Obliczanie Real A-A (np.tile 2x)...")
    ds = tf.data.TFRecordDataset(ds_path).map(parse_example).shuffle(8192)
    beats = list(ds.take(n).as_numpy_iterator())
    valid = 0
    for b in beats:
        sig = np.tile(b[:, 0], 2)
        try:
            peaks = _detect_peaks(sig, sr)
            if len(peaks) > 0: valid += 1
        except Exception:
            pass
    return valid / n if n > 0 else 0

def test_real_5beats(ds_path, n=500, k=5, sr=360):
    print("   [*] Obliczanie Real 5-beats (concat)...")
    ds = tf.data.TFRecordDataset(ds_path).map(parse_example).shuffle(8192)
    all_beats = list(ds.take(n * k).as_numpy_iterator())
    valid_strict, valid_loose = 0, 0
    for i in range(n):
        chunk = all_beats[i*k:(i+1)*k]
        if len(chunk) < k: break
        sig = np.concatenate([b[:, 0] for b in chunk])
        try:
            peaks = _detect_peaks(sig, sr)
            n_peaks = len(peaks)
            if n_peaks >= k - 1: valid_strict += 1
            if n_peaks >= k // 2: valid_loose += 1
        except Exception:
            pass
    return valid_strict / n, valid_loose / n

def test_fake_AA(generator, n=500, sr=360):
    print("   [*] Obliczanie Fake A-A (np.tile 2x)...")
    valid = 0
    for _ in range(n):
        z = tf.random.normal([1, LATENT_DIM])
        beat = generator(z, training=False).numpy()[0, :, 0]
        sig = np.tile(beat, 2)
        try:
            peaks = _detect_peaks(sig, sr)
            if len(peaks) > 0: valid += 1
        except Exception:
            pass
    return valid / n if n > 0 else 0

def test_fake_5beats_tiled(generator, n=500, k=5, sr=360):
    print("   [*] Obliczanie Fake 5-beats (np.tile 5x)...")
    valid_strict, valid_loose = 0, 0
    for _ in range(n):
        z = tf.random.normal([1, LATENT_DIM])
        beat = generator(z, training=False).numpy()[0, :, 0]
        sig = np.tile(beat, k)
        try:
            peaks = _detect_peaks(sig, sr)
            n_peaks = len(peaks)
            if n_peaks >= k - 1: valid_strict += 1
            if n_peaks >= k // 2: valid_loose += 1
        except Exception:
            pass
    return valid_strict / n, valid_loose / n

def test_fake_5beats_concat(generator, n=500, k=5, sr=360):
    print("   [*] Obliczanie Fake 5-beats (concat 5 roznych)...")
    valid_strict, valid_loose = 0, 0
    for _ in range(n):
        z = tf.random.normal([k, LATENT_DIM])
        beats = generator(z, training=False).numpy()
        sig = np.concatenate([beats[i, :, 0] for i in range(k)])
        try:
            peaks = _detect_peaks(sig, sr)
            n_peaks = len(peaks)
            if n_peaks >= k - 1: valid_strict += 1
            if n_peaks >= k // 2: valid_loose += 1
        except Exception:
            pass
    return valid_strict / n, valid_loose / n

# ==========================================
# URUCHOMIENIE
# ==========================================
def run_all_tests():
    print(f"\n--- URUCHAMIANIE TESTOW (N={N_SAMPLES}) ---")
    
    if not os.path.exists(TFRECORD_PATH):
        print(f"BLAD: Brak pliku z danymi ({TFRECORD_PATH})")
        return
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"BLAD: Brak pliku wag generatora ({CHECKPOINT_PATH})")
        return

    print("[*] Inicjalizacja modelu V2 i ladowanie wag...")
    generator = define_generator()
    generator.load_weights(CHECKPOINT_PATH)

    res_real_aa = test_real_AA(TFRECORD_PATH, n=N_SAMPLES)
    r_strict, r_loose = test_real_5beats(TFRECORD_PATH, n=N_SAMPLES)
    
    res_fake_aa = test_fake_AA(generator, n=N_SAMPLES)
    ft_strict, ft_loose = test_fake_5beats_tiled(generator, n=N_SAMPLES)
    fc_strict, fc_loose = test_fake_5beats_concat(generator, n=N_SAMPLES)

    print("\n--- URUCHAMIANIE DELINEACJI ---")
    delin_real_any, delin_real_rate = delineate_real(TFRECORD_PATH, n=N_SAMPLES)
    delin_fake_any, delin_fake_rate = delineate_fake(generator, n=N_SAMPLES)

    print("\n" + "="*70)
    print("                   WYNIKI: DETEKCJA R-PEAKOW")
    print("="*70)
    print(f" Real A-A (tile 2x):         {res_real_aa*100:6.1f}%")
    print(f" Real 5-beats (concat):      strict={r_strict*100:5.1f}%   loose={r_loose*100:5.1f}%")
    print("-" * 70)
    print(f" Fake A-A (tile 2x):         {res_fake_aa*100:6.1f}%")
    print(f" Fake 5-beats (tile 5x):     strict={ft_strict*100:5.1f}%   loose={ft_loose*100:5.1f}%")
    print(f" Fake 5-beats (concat 5x):   strict={fc_strict*100:5.1f}%   loose={fc_loose*100:5.1f}%")
    
    print("\n" + "="*70)
    print("             WYNIKI: DELINEACJA (Czy wykryto jakikolwiek?)")
    print("="*70)
    print(f" REAL: P={delin_real_any['P']*100:5.1f}% | Q={delin_real_any['Q']*100:5.1f}% | S={delin_real_any['S']*100:5.1f}% | T={delin_real_any['T']*100:5.1f}%")
    print(f" FAKE: P={delin_fake_any['P']*100:5.1f}% | Q={delin_fake_any['Q']*100:5.1f}% | S={delin_fake_any['S']*100:5.1f}% | T={delin_fake_any['T']*100:5.1f}%")

    print("\n" + "="*70)
    print("             WYNIKI: DELINEACJA (Frakcja wykrytych w srodku)")
    print("="*70)
    print(f" REAL: P={delin_real_rate['P']*100:5.1f}% | Q={delin_real_rate['Q']*100:5.1f}% | S={delin_real_rate['S']*100:5.1f}% | T={delin_real_rate['T']*100:5.1f}%")
    print(f" FAKE: P={delin_fake_rate['P']*100:5.1f}% | Q={delin_fake_rate['Q']*100:5.1f}% | S={delin_fake_rate['S']*100:5.1f}% | T={delin_fake_rate['T']*100:5.1f}%")
    print("="*70 + "\n")

if __name__ == "__main__":
    run_all_tests()
