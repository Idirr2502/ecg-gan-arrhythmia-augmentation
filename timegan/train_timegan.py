"""
Training entry point for the adapted TimeGAN (Experiment A) on normal ECG beats.

Input: 256-sample, two-channel (MLII + second lead) segments centred on the R peak,
built by data_preparation/dataset_new.py. Run from the repository root:
    uv run python timegan/train_timegan.py

This is the final iteration ("FULL_FIX"); see the README for the history.
"""

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import os, datetime, time

os.environ['TF_XLA_FLAGS'] = '--tf_xla_enable_xla_devices=false'
os.environ['CUDA_CACHE_DISABLE'] = '1'  
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from TimeGAN_tensorflow2.hider.timegan.timegan import train_timegan as tg_train

SEQ_LEN = 256          
NUM_CHANNELS = 2       
DATASET_FILE = "data/processed/ekg_centered_256_N_only.tfrecord" 

CHECKPOINT_PATH = None 

def parse_example_local(example_proto):
    feature_description = {'signal': tf.io.FixedLenFeature([SEQ_LEN * NUM_CHANNELS], dtype=tf.float32)}
    example = tf.io.parse_single_example(example_proto, feature_description)
    return tf.reshape(example['signal'], [SEQ_LEN, NUM_CHANNELS])

def load_dataset(tfrecord_path):
    print(f"[INFO] Loading dataset from: {tfrecord_path}")
    if not os.path.exists(tfrecord_path):
        raise FileNotFoundError(f"File not found: {tfrecord_path}")

    raw_dataset = tf.data.TFRecordDataset(tfrecord_path)
    ds = raw_dataset.map(parse_example_local)
    sequences = [seg.numpy() for seg in ds]
    print(f"[INFO] Loaded segments: {len(sequences)}")
    return sequences, None

def run_timegan(tfrecord_path):
    ori_data, _ = load_dataset(tfrecord_path)

    class Args:
        module_name = 'gru'      
        hidden_dim = 256         
        z_dim = 128            
        feature_dim = NUM_CHANNELS 
        max_seq_len = SEQ_LEN  
        batch_size = 256         
        
        embedding_iterations = 8000
        supervised_iterations = 10000
        
        joint_iterations = 50000 
        
        stage1_iterations = 25000     
        generator_warmup_steps = 5000 

        eta = 10.0               
        gen_type = 'gan'
        optimizer = 'adam'
        epsilon = 1e-8
        exp_name = "timegan_ecg_FULL_FIX"

    args = Args()
    print(f"[INFO] Running TimeGAN for ECG (Len={args.max_seq_len})...")

    current_starting_phase = 'joint' if CHECKPOINT_PATH else 'embedding'
    current_load_path = CHECKPOINT_PATH

    generated_data, log_dir = tg_train(
        ori_data, 
        None, 
        args, 
        starting_phase=current_starting_phase, 
        load_path=current_load_path
    )

    return log_dir

if __name__ == "__main__":
    if not os.path.exists(DATASET_FILE):
        print(f"ERROR: File {DATASET_FILE} not found.")
    else:
        run_timegan(DATASET_FILE)