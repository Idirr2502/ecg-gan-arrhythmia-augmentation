# -*- coding: utf-8 -*-
"""
Dataset builder dla CGAN MIT-BIH (CONDITIONAL) z cechami R-R.

ZMIANA WZGLEDEM POPRZEDNIEJ WERSJI:
  - Po zbudowaniu zbioru TRAIN liczone sa statystyki z-score (srednia, std)
    dla 3 cech RR i zapisywane do cgan_vect_datasets/rr_stats.npz
  - W tfrecord nadal zapisujemy SUROWE RR w sekundach (do wykresow/interpretacji).
    Normalizacja stosowana jest dopiero przy wczytaniu w train_cgan i tstr_eval.
  - Dzieki temu sekundy moga byc "nieprecyzyjne" - z-score i tak sprowadza je
    do wspolnej skali (odchylenie od sredniej), wiec jednostka przestaje miec znaczenie.

Format example w TFRecord:
  signal: float[256*2]
  label:  float[8]   one-hot
  rr_features: float[3]  SUROWE sekundy (pre-RR, post-RR, local-median-RR)
"""

import wfdb
import os
import random
import numpy as np
import tensorflow as tf
from collections import Counter, defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from utilities import filters

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ============================================
# KONFIGURACJA
# ============================================
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

LOWCUT = 1.2
HIGHCUT = 120.0
STOP_BAND_LOW = 49.0
STOP_BAND_HIGH = 61.0
SAMPLING_RATE = 360.0

NUM_CHANNELS = 2
SEGMENT_LEN = 256
SAMPLES_BEFORE_R = 100
SAMPLES_AFTER_R = SEGMENT_LEN - SAMPLES_BEFORE_R

CLASSES_ORDER = ['N', 'L', 'R', 'A', 'V', 'F', '/', 'f']
NUM_CLASSES = len(CLASSES_ORDER)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES_ORDER)}

AAMI_MAPPING = {
    'N': 'N', 'L': 'N', 'R': 'N',
    'A': 'S',
    'V': 'V',
    'F': 'F',
    '/': 'Q', 'f': 'Q',
}

TRAIN_RECORDS = ["101", "102", "104", "106", "107", "108", "109", "112", "115",
                 "116", "118", "119", "122", "201", "203", "205", "207", "208",
                 "209", "212", "215", "220", "223", "230"]

TEST_RECORDS = ["100", "103", "105", "111", "113", "117", "121", "123", "200",
                "202", "210", "213", "214", "219", "221", "222", "228", "231",
                "232", "233", "234", "217"]

F_HYBRID_RECORDS = ["102"]

CAP_LIMITS = {'N': 5000, '/': 5000}
AUG_MULTIPLIERS = {'A': 3, 'F': 5, 'f': 3}

DATA_PATH = "data/mitdb"
OUTPUT_DIR = "cgan_vect_datasets"
RR_STATS_PATH = os.path.join(OUTPUT_DIR, "rr_stats.npz")


# ============================================
# FILTRY I NORMALIZACJA SYGNALU
# ============================================
def signal_filtering(sig_nd):
    if sig_nd.ndim == 1:
        sig_nd = np.expand_dims(sig_nd, axis=-1)
    filtered = np.zeros_like(sig_nd)
    for i in range(sig_nd.shape[1]):
        ch = sig_nd[:, i]
        ch = filters.bandpass_filter(ch, SAMPLING_RATE, LOWCUT, HIGHCUT)
        ch = filters.bandstop_filter(ch, SAMPLING_RATE, STOP_BAND_LOW, STOP_BAND_HIGH)
        filtered[:, i] = ch
    return filtered


def normalize_global_record(sig_nd):
    if sig_nd.ndim == 1:
        sig_nd = np.expand_dims(sig_nd, axis=-1)
    normalized = np.zeros_like(sig_nd, dtype=np.float32)
    for i in range(sig_nd.shape[1]):
        ch = sig_nd[:, i].astype(np.float32)
        g_min = np.min(ch)
        g_max = np.max(ch)
        delta = g_max - g_min
        if delta == 0:
            normalized[:, i] = ch - np.mean(ch)
        else:
            normalized[:, i] = 2 * (ch - g_min) / delta - 1
    return np.clip(normalized, -1.0, 1.0)


def normalize_segment(segment):
    seg = np.copy(segment)
    for ch in range(seg.shape[1]):
        iso_region = np.concatenate([seg[:25, ch], seg[-25:, ch]])
        baseline = np.median(iso_region)
        seg[:, ch] = seg[:, ch] - baseline
        peak = np.max(np.abs(seg[:, ch]))
        if peak > 0:
            seg[:, ch] = seg[:, ch] / peak
    return np.clip(seg, -1.0, 1.0)


# ============================================
# EKSTRAKCJA SEGMENTOW + R-R FEATURES
# ============================================
def extract_segments_from_record(record_name, data_path, time_shift=0):
    try:
        record = wfdb.rdrecord(f"{data_path}/{record_name}")
        annotation = wfdb.rdann(f"{data_path}/{record_name}", 'atr')
    except Exception as e:
        print(f"[BLAD] {record_name}: {e}")
        return []

    if record.p_signal.shape[1] < NUM_CHANNELS:
        return []

    signal = record.p_signal[:, :NUM_CHANNELS]
    qrs_locs = annotation.sample
    qrs_labels = annotation.symbol

    signal = signal_filtering(signal)
    signal = normalize_global_record(signal)

    segments = []
    sig_len = len(signal)
    rr_intervals = np.diff(qrs_locs)

    for i in range(1, len(qrs_locs) - 1):
        r_peak_idx = qrs_locs[i] + time_shift
        r_label = qrs_labels[i]

        if r_label not in CLASS_TO_IDX:
            continue

        start_idx = r_peak_idx - SAMPLES_BEFORE_R
        end_idx = r_peak_idx + SAMPLES_AFTER_R
        if start_idx < 0 or end_idx > sig_len:
            continue

        seg = np.copy(signal[start_idx:end_idx, :])
        seg = normalize_segment(seg)

        pre_rr = (qrs_locs[i] - qrs_locs[i-1]) / SAMPLING_RATE
        post_rr = (qrs_locs[i+1] - qrs_locs[i]) / SAMPLING_RATE
        start_local = max(0, i - 10)
        local_rr_samples = np.median(rr_intervals[start_local:i])
        local_rr = local_rr_samples / SAMPLING_RATE

        rr_features = np.array([pre_rr, post_rr, local_rr], dtype=np.float32)
        segments.append((seg.astype(np.float32), r_label, rr_features))

    return segments


def augment_segment(segment):
    seg = np.copy(segment)
    scale = np.random.uniform(0.95, 1.05)
    seg = seg * scale
    return np.clip(seg, -1.0, 1.0).astype(np.float32)


# ============================================
# BUDOWANIE ZBIOROW
# ============================================
def collect_segments(records, data_path, hybrid_f_records=None, take_f_from_hybrid=False):
    if hybrid_f_records is None:
        hybrid_f_records = []

    all_segments = []
    print(f"\nPrzetwarzanie {len(records)} rekordow...")

    for rec_name in records:
        is_hybrid = rec_name in hybrid_f_records
        segs = extract_segments_from_record(rec_name, data_path, time_shift=0)
        if not segs:
            continue
        for seg, label, rr_features in segs:
            if is_hybrid:
                if take_f_from_hybrid:
                    if label != 'f':
                        continue
                else:
                    if label == 'f':
                        continue
            all_segments.append((seg, label, rr_features))

    return all_segments


def apply_cap_and_aug(segments, records_for_aug, data_path):
    by_class = defaultdict(list)
    for seg, label, rr_features in segments:
        by_class[label].append((seg, rr_features))

    print("\n--- Cap i augmentacja ---")
    final = []

    for label in CLASSES_ORDER:
        original = by_class.get(label, [])
        n_orig = len(original)
        if n_orig == 0:
            print(f"  {label}: BRAK probek")
            continue

        if label in CAP_LIMITS:
            limit = CAP_LIMITS[label]
            if n_orig > limit:
                random.shuffle(original)
                original = original[:limit]
                print(f"  {label}: cap {n_orig} -> {limit}")

        aug_mult = AUG_MULTIPLIERS.get(label, 1)
        if aug_mult > 1:
            augmented = list(original)
            for _ in range(aug_mult - 1):
                for seg, rr_feat in original:
                    shift = np.random.randint(-3, 4)
                    rolled = np.roll(seg, shift=shift, axis=0)
                    if shift > 0:
                        rolled[:abs(shift), :] = rolled[abs(shift):abs(shift)+1, :]
                    elif shift < 0:
                        rolled[shift:, :] = rolled[shift-1:shift, :]
                    augmented_seg = augment_segment(rolled)
                    augmented.append((augmented_seg, rr_feat))
            print(f"  {label}: aug x{aug_mult}: {n_orig} -> {len(augmented)}")
            final.extend([(s, label, rr) for s, rr in augmented])
        else:
            print(f"  {label}: bez aug ({n_orig})")
            final.extend([(s, label, rr) for s, rr in original])

    return final


# ============================================
# STATYSTYKI RR (z-score) - liczone na TRAIN
# ============================================
def compute_and_save_rr_stats(train_segments, path):
    """
    Liczy srednia i std dla 3 cech RR na zbiorze TRAIN.
    Zapisuje do .npz. Stosowane pozniej przy wczytaniu (train_cgan, tstr_eval).
    """
    rr_all = np.array([rr for _, _, rr in train_segments], dtype=np.float64)
    mean = rr_all.mean(axis=0)
    std = rr_all.std(axis=0)
    # Guard - gdyby ktoras cecha miala zerowa wariancje
    std = np.where(std < 1e-6, 1.0, std)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, mean=mean.astype(np.float32), std=std.astype(np.float32))

    print("\n=== Statystyki RR (z-score, liczone na TRAIN) ===")
    print(f"  {'Cecha':<12}{'srednia [s]':>14}{'std [s]':>12}")
    names = ['pre_RR', 'post_RR', 'local_RR']
    for i, nm in enumerate(names):
        print(f"  {nm:<12}{mean[i]:>14.4f}{std[i]:>12.4f}")
    print(f"  [*] Zapisano statystyki RR do {path}")


# ============================================
# ZAPIS DO TFRECORD
# ============================================
def write_tfrecord(segments_with_labels, output_path):
    random.shuffle(segments_with_labels)
    n_written = 0
    with tf.io.TFRecordWriter(output_path) as writer:
        for seg, label_char, rr_features in segments_with_labels:
            label_idx = CLASS_TO_IDX[label_char]
            label_onehot = np.zeros(NUM_CLASSES, dtype=np.float32)
            label_onehot[label_idx] = 1.0
            seg_flat = seg.flatten().astype(np.float32)

            example = tf.train.Example(features=tf.train.Features(feature={
                'signal': tf.train.Feature(float_list=tf.train.FloatList(value=seg_flat)),
                'label': tf.train.Feature(float_list=tf.train.FloatList(value=label_onehot.tolist())),
                'rr_features': tf.train.Feature(float_list=tf.train.FloatList(value=rr_features.tolist())),
            }))
            writer.write(example.SerializeToString())
            n_written += 1

    return n_written


def report_class_counts(segments_with_labels, name):
    counts = Counter(label for _, label, _ in segments_with_labels)
    print(f"\n=== Licznosc klas dla {name} ===")
    print(f"{'Klasa':<8}{'Liczba':>10}{'%':>8}{'AAMI':>8}")
    print("-" * 40)
    total = len(segments_with_labels)
    for cls in CLASSES_ORDER:
        n = counts.get(cls, 0)
        pct = 100.0 * n / total if total else 0
        aami = AAMI_MAPPING.get(cls, '?')
        print(f"{cls:<8}{n:>10}{pct:>7.1f}%{aami:>8}")
    print("-" * 40)
    print(f"{'SUMA':<8}{total:>10}")


# ============================================
# MAIN
# ============================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("DATASET BUILDER - CGAN MIT-BIH (CONDITIONAL + RR VECTORS)")
    print("=" * 60)

    # ====== TRAIN ======
    print("\n" + "=" * 60)
    print("ZBIOR TRENINGOWY")
    print("=" * 60)

    train_segs = collect_segments(
        TRAIN_RECORDS, DATA_PATH,
        hybrid_f_records=F_HYBRID_RECORDS,
        take_f_from_hybrid=False
    )
    print(f"\nPobranych segmentow RAW (train): {len(train_segs)}")
    report_class_counts(train_segs, "TRAIN RAW")

    train_final = apply_cap_and_aug(train_segs, TRAIN_RECORDS, DATA_PATH)
    report_class_counts(train_final, "TRAIN FINAL")

    # >>> NOWE: licz statystyki RR na finalnym TRAIN i zapisz <<<
    compute_and_save_rr_stats(train_final, RR_STATS_PATH)

    train_path = os.path.join(OUTPUT_DIR, "train.tfrecord")
    n_train = write_tfrecord(train_final, train_path)
    print(f"\n[*] Zapisano {n_train} probek do {train_path}")

    # ====== TEST ======
    print("\n" + "=" * 60)
    print("ZBIOR TESTOWY")
    print("=" * 60)

    test_segs_standard = collect_segments(
        TEST_RECORDS, DATA_PATH,
        hybrid_f_records=None,
        take_f_from_hybrid=False
    )
    test_segs_hybrid = collect_segments(
        F_HYBRID_RECORDS, DATA_PATH,
        hybrid_f_records=F_HYBRID_RECORDS,
        take_f_from_hybrid=True
    )
    print(f"\nDodano {len(test_segs_hybrid)} probek 'f' z {F_HYBRID_RECORDS} (hybrid rule)")

    test_final = test_segs_standard + test_segs_hybrid
    print(f"\nLacznie test segmentow: {len(test_final)}")
    report_class_counts(test_final, "TEST FINAL")

    test_path = os.path.join(OUTPUT_DIR, "test.tfrecord")
    n_test = write_tfrecord(test_final, test_path)
    print(f"\n[*] Zapisano {n_test} probek do {test_path}")

    print("\n" + "=" * 60)
    print(f"GOTOWE. Pliki w: {OUTPUT_DIR}/")
    print("  - train.tfrecord")
    print("  - test.tfrecord")
    print("  - rr_stats.npz  (statystyki z-score dla RR)")
    print("=" * 60)


if __name__ == "__main__":
    main()