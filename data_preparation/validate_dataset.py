"""
Sanity check of the normal-beat dataset with NeuroKit2: is an R peak detected in
every segment, and is it at the expected position (sample 100)?

A 256-sample window is too short for NeuroKit2's peak detector, so each segment
is tiled N_REPEATS times into a longer signal and the detected peaks are mapped
back onto the 0-255 window.
"""

import tensorflow as tf
import numpy as np
import neurokit2 as nk
import os
import time

# === CONFIG ===
FILE_PATH = "data/processed/ekg_centered_256_N_only.tfrecord"
SEQ_LEN = 256
NUM_CHANNELS = 2
SAMPLING_RATE = 360

# --- SETTINGS FOR THE SHORT WINDOW ---
TARGET_PEAK = 100  # the R peak is placed at sample 100
N_REPEATS = 5      # how many times to tile the signal so NK2 has a "run-up"

def parse_example(example_proto):
    feature_description = {
        'signal': tf.io.FixedLenFeature([SEQ_LEN * NUM_CHANNELS], dtype=tf.float32),
    }
    example = tf.io.parse_single_example(example_proto, feature_description)
    signal = tf.reshape(example['signal'], [SEQ_LEN, NUM_CHANNELS])
    return signal

def validate_full_dataset():
    if not os.path.exists(FILE_PATH):
        print("ERROR: File not found: " + FILE_PATH)
        return

    raw_dataset = tf.data.TFRecordDataset(FILE_PATH)
    parsed_dataset = raw_dataset.map(parse_example)

    print("--- STARTING FULL DATASET VALIDATION (NK2) ---")
    print("Path: " + FILE_PATH)
    print(f"Mode: Glued signal ({N_REPEATS}x), Target Peak: {TARGET_PEAK}")

    success_count = 0
    fail_count = 0
    total_count = 0
    offsets = []
    
    start_time = time.time()

    for sig in parsed_dataset:
        total_count += 1
        sig_np = sig.numpy()[:, 0] # analyse the MLII channel
        
        try:
            # 1. TILING: build an artificial, longer signal
            glued_sig = np.tile(sig_np, N_REPEATS)
            
            # 2. CLEANING AND PEAK DETECTION ON THE LONG SIGNAL
            cleaned = nk.ecg_clean(glued_sig, sampling_rate=SAMPLING_RATE)
            _, info = nk.ecg_peaks(cleaned, sampling_rate=SAMPLING_RATE, correct_artifacts=False)
            
            peaks_glued = info['ECG_R_Peaks']
            
            if len(peaks_glued) > 0:
                # 3. MAPPING: map positions back onto the 0-255 window
                peaks_mapped = peaks_glued % SEQ_LEN
                
                success_count += 1
                
                # take the peak closest to the expected position
                closest_peak = peaks_mapped[np.argmin(np.abs(peaks_mapped - TARGET_PEAK))]
                offsets.append(closest_peak)
            else:
                fail_count += 1
                
        except Exception:
            fail_count += 1
            
        if total_count % 1000 == 0:
            elapsed = time.time() - start_time
            print(f"Processed: {total_count} segments... Time: {round(elapsed, 1)}s")

    end_time = time.time()
    duration = end_time - start_time
    success_rate = (success_count / total_count) * 100 if total_count > 0 else 0
    avg_peak_pos = np.mean(offsets) if offsets else 0
    std_peak_pos = np.std(offsets) if offsets else 0

    print("\n--- FINAL REPORT ---")
    print(f"Duration: {round(duration, 1)} s")
    print(f"Total segments: {total_count}")
    print(f"Success (NK2 OK): {success_count} ({round(success_rate, 2)}%)")
    print(f"Failed (No peak): {fail_count}")
    print(f"Avg R-peak position: {round(avg_peak_pos, 2)} (Std: {round(std_peak_pos, 2)})")
    
    if success_rate > 99:
        print("\nSTATUS: DATASET PERFECT. Go for it!")
    elif success_rate > 95:
        print("\nSTATUS: DATASET GOOD.")
    else:
        print("\nSTATUS: CRITICAL. Check your filters/dataset.")

if __name__ == "__main__":
    validate_full_dataset()