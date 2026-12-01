"""
Dataset builder for the unconditional experiments (TimeGAN, WGAN-GP): normal beats only.

All 48 MIT-BIH records are filtered, globally normalized and cut into 256-sample
windows centred on the R peak (100 samples before R). Only normal beats
('N' and '.') are kept, capped at MAX_SAMPLES, and written to a TFRecord.
"""

import wfdb
import matplotlib.pyplot as plt
from utilities import filters
import numpy as np
import tensorflow as tf
import os
import random

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

lowcut = 1.2
highcut = 120.0
stop_band_low = 49.0
stop_band_high = 61.0
sampling_rate = 360.0

NUM_CHANNELS = 2
SEGMENT_LEN = 256

SAMPLES_BEFORE_R = 100
SAMPLES_AFTER_R = SEGMENT_LEN - SAMPLES_BEFORE_R
MAX_SAMPLES = 15000

def signal_filtering(sig_nd):
    if sig_nd.ndim == 1:
        sig_nd = np.expand_dims(sig_nd, axis=-1)
    filtered_sig_nd = np.zeros_like(sig_nd)
    for i in range(sig_nd.shape[1]):
        channel = sig_nd[:, i]
        channel = filters.bandpass_filter(channel, sampling_rate, lowcut, highcut)
        channel = filters.bandstop_filter(channel, sampling_rate, stop_band_low, stop_band_high)
        filtered_sig_nd[:, i] = channel
    return filtered_sig_nd

def normalize_global_record(sig_nd):
    if sig_nd.ndim == 1:
        sig_nd = np.expand_dims(sig_nd, axis=-1)
        
    normalized_sig_nd = np.zeros_like(sig_nd, dtype=np.float32)
    
    for i in range(sig_nd.shape[1]):
        channel = sig_nd[:, i].astype(np.float32)
        g_min = np.min(channel)
        g_max = np.max(channel)
        delta = g_max - g_min
        
        if delta == 0:
            normalized_sig_nd[:, i] = channel - np.mean(channel)
        else:
            normalized_sig_nd[:, i] = 2 * (channel - g_min) / delta - 1
            
    normalized_sig_nd = np.clip(normalized_sig_nd, -1.0, 1.0)
    return normalized_sig_nd

def balance_dataset(segments, labels, allowed_labels):
    print("\n--- PREPARING THE DATASET ---")
    class_dict = {}
    for seg, lbl_set in zip(segments, labels):
        valid_labels = [l for l in lbl_set if l in allowed_labels]
        if not valid_labels:
            continue
            
        primary_label = valid_labels[0]
        if primary_label == '.': primary_label = 'N'
            
        if primary_label not in class_dict:
            class_dict[primary_label] = []
        class_dict[primary_label].append((seg, lbl_set))
        
    counts = {k: len(v) for k, v in class_dict.items()}
    print(f"Initial distribution: {counts}")
    
    if not counts:
        return [], []
        
    min_count = min(counts.values())
    if min_count > MAX_SAMPLES:
        min_count = MAX_SAMPLES
        
    print(f"Trimming classes to: {min_count} (maximum limit: {MAX_SAMPLES})")
    
    balanced_segments = []
    balanced_labels = []
    
    for k, v in class_dict.items():
        random.shuffle(v)
        selected = v[:min_count]
        for seg, lbl in selected:
            balanced_segments.append(seg)
            balanced_labels.append(lbl)
            
    return balanced_segments, balanced_labels

def plot_class_samples(segments, labels, allowed_labels):
    print(f"Generating preview (filter lowcut={lowcut}Hz)...")
    samples_to_plot = {}
    
    for seg, lbl_set in zip(segments, labels):
        valid_labels = [l for l in lbl_set if l in allowed_labels]
        if not valid_labels: continue
        primary_label = valid_labels[0]
        if primary_label == '.': primary_label = 'N'
            
        if primary_label not in samples_to_plot:
            samples_to_plot[primary_label] = seg
        if len(samples_to_plot) == 1: break
            
    fig, axs = plt.subplots(len(samples_to_plot), 1, figsize=(12, 3))
    if len(samples_to_plot) == 1: axs = [axs]
        
    time_axis = np.arange(SEGMENT_LEN) / sampling_rate
    
    for idx, (cls_name, seg) in enumerate(samples_to_plot.items()):
        axs[idx].plot(time_axis, seg[:, 0], label='MLII (Ch0)', linewidth=1.2)
        axs[idx].plot(time_axis, seg[:, 1], label='Ch1 (second lead)', alpha=0.7, linewidth=1.2)
        
        axs[idx].axhline(0, color='r', linestyle='--', alpha=0.5, label='Isoline (0)')
        axs[idx].axvline(x=SAMPLES_BEFORE_R/sampling_rate, color='g', linestyle=':', alpha=0.5, label='QRS centre')
        
        axs[idx].set_title(f"Class: {cls_name} (filter: {lowcut}Hz - 120Hz)")
        axs[idx].set_ylim([-1.1, 1.1])
        axs[idx].grid(True, alpha=0.3)
        axs[idx].legend(loc='upper right')
        
    plt.xlabel("Time [s]")
    plt.tight_layout()
    plt.savefig("data/processed/class_preview_N_only.png")
    print("Saved preview to: data/processed/class_preview_N_only.png\n")

def write_tfrecord(segments, labels, filename):
    combined = list(zip(segments, labels))
    random.shuffle(combined)
    count = 0
    with tf.io.TFRecordWriter(filename) as writer:
        for segment, label_set in combined:
            segment_flat = segment.flatten().astype(np.float32)
            example = tf.train.Example(features=tf.train.Features(feature={
                'signal': tf.train.Feature(float_list=tf.train.FloatList(value=segment_flat))
            }))
            writer.write(example.SerializeToString())
            count += 1
    return count

def segment_centered_ecg(record_name, path, filter=True, normalize=True):
    record = wfdb.rdrecord(f"{path}/{record_name}")
    annotation = wfdb.rdann(f"{path}/{record_name}", 'atr')

    if record.p_signal.shape[1] < NUM_CHANNELS:
        return [], []

    signal = record.p_signal[:, :NUM_CHANNELS]
    qrs_locs = annotation.sample
    qrs_labels = annotation.symbol

    if filter:
        signal = signal_filtering(signal)
    
    if normalize:
        signal = normalize_global_record(signal)

    segments = []
    labels_per_segment = []
    sig_len = len(signal)

    for i in range(len(qrs_locs)):
        r_peak_idx = qrs_locs[i]
        r_label = qrs_labels[i]
        
        start_idx = r_peak_idx - SAMPLES_BEFORE_R
        end_idx = r_peak_idx + SAMPLES_AFTER_R
        
        if start_idx < 0 or end_idx > sig_len:
            continue
            
        segment = np.copy(signal[start_idx:end_idx, :])
        for ch in range(segment.shape[1]):
            iso_region = np.concatenate([segment[:25, ch], segment[-25:, ch]])
            baseline = np.median(iso_region)
            segment[:, ch] = segment[:, ch] - baseline
            
            peak = np.max(np.abs(segment[:, ch]))
            if peak > 0:
                segment[:, ch] = segment[:, ch] / peak
                
        segment = np.clip(segment, -1.0, 1.0)
        
        labels_per_segment.append({r_label})
        segments.append(segment.astype(np.float32))

    return segments, labels_per_segment

def segment_multiple_ecg(record_list, data_path, filter=True, normalize=True):
    all_segments = []
    all_labels = []
    print(f"Processing {len(record_list)} MIT-BIH records...")
    for record_name in record_list:
        segments, labels = segment_centered_ecg(record_name, data_path, filter, normalize)
        all_segments.extend(segments)
        all_labels.extend(labels)
    return all_segments, all_labels

if __name__ == "__main__":
    record_list = [
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119", "121",
    "122", "123", "124", "200", "201", "202", "203", "205", "207", "208",
    "209", "210", "212", "213", "214", "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231", "232", "233", "234"
    ]
    data_path = "data/mitdb"
    
    allowed_labels = {'.', 'N'}

    raw_segments, raw_labels = segment_multiple_ecg(record_list, data_path, filter=True, normalize=True)
    balanced_segments, balanced_labels = balance_dataset(raw_segments, raw_labels, allowed_labels)

    if len(balanced_segments) > 0:
        plot_class_samples(balanced_segments, balanced_labels, allowed_labels)
        output_file = "data/processed/ekg_centered_256_N_only.tfrecord"
        num_written = write_tfrecord(balanced_segments, balanced_labels, output_file)
        print(f"DONE: saved {num_written} segments to {output_file}.")
    else:
        print("Error: no data.")