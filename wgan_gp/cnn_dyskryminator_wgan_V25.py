# -*- coding: utf-8 -*-
"""
CNN two-sample classifier test for WGAN-GP - evaluates versions V2-V5 in a single run.

Based 1:1 on the original cnn_discriminator.py (same CNN architecture,
same data protocol and split with random_state=26). Added ONLY:
  - a loop over versions V2-V5
  - a generator architecture switch (V2-V4 without attention, V5 with attention)

Thanks to the identical CNN and split, the numbers are directly comparable between
versions AND with earlier results (V2 99.95, V3 99.70, V4 99.30, V5 99.90).

Only the generator is loaded (not the critic) - V2 has only gen_final.
"""

import os, sys, warnings, site
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"   # workaround for a ptxas 12.3.x bug on the A100 cluster

# ptxas fix (NVIDIA library paths; harmless where they do not exist)
try:
    site_packages = site.getsitepackages()[0]
    nvidia_base = os.path.join(site_packages, "nvidia")
    nvcc_bin = os.path.join(nvidia_base, "cuda_nvcc", "bin")
    libs = [os.path.join(nvidia_base, x, "lib") for x in
            ["cudnn","cuda_nvcc","cuda_runtime","cufft","cublas"]]
    if os.path.exists(nvcc_bin):
        os.environ["PATH"] = nvcc_bin + os.pathsep + os.environ.get("PATH","")
    ld = os.environ.get("LD_LIBRARY_PATH","")
    for lp in libs:
        if os.path.exists(lp): ld = lp + os.pathsep + ld
    os.environ["LD_LIBRARY_PATH"] = ld
except Exception as e:
    print(f"[Warning] NVIDIA path config: {e}")

import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential, Input, Model
from tensorflow.keras.layers import (
    Dense, Reshape, UpSampling1D, Conv1D, Flatten, LeakyReLU,
    LayerNormalization, Dropout, BatchNormalization,
    GlobalAveragePooling1D, MaxPooling1D, MultiHeadAttention, Add
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split

tf.get_logger().setLevel("ERROR")

# ========= CONFIG (same as the original cnn_discriminator.py) =========
SEQ_LEN = 256
NUM_CHANNELS = 2
LATENT_DIM = 128
ATTN_HEADS = 4
ATTN_KEY_DIM = 32

N_TRAIN_PER_CLASS = 5000
N_VAL_PER_CLASS = 1000
N_TEST_PER_CLASS = 1000

CNN_BATCH_SIZE = 64
CNN_EPOCHS = 50
CNN_LR = 1e-4
PATIENCE = 8

TFRECORD_PATH = "data/processed/ekg_centered_256_N_only.tfrecord"

# Versions: (name, checkpoint, uses_attention)
VERSIONS = [
    ("V2", "outputs/checkpoints_wgangp_v2/gen_final.weights.h5", False),
    ("V3", "outputs/checkpoints_wgangp_v3/gen_final.weights.h5", False),
    ("V4", "outputs/checkpoints_wgangp_v4/gen_final.weights.h5", False),
    ("V5", "outputs/checkpoints_wgangp_v5/gen_final.weights.h5", True),
]

# ========= DATASET =========
def parse_example(example_proto):
    fd = {"signal": tf.io.FixedLenFeature([SEQ_LEN * NUM_CHANNELS], dtype=tf.float32)}
    ex = tf.io.parse_single_example(example_proto, fd)
    return tf.reshape(ex["signal"], (SEQ_LEN, NUM_CHANNELS))

def load_real_signals(ds_path, n_total):
    ds = tf.data.TFRecordDataset(ds_path).map(parse_example).shuffle(8192, seed=26)
    samples = list(ds.take(n_total).as_numpy_iterator())
    return np.stack(samples, axis=0).astype(np.float32)

# ========= GENERATORS (two architectures) =========
def define_generator_plain():
    """V2-V4: Sequential, without attention (as in train_wgan_v4)."""
    base_steps = SEQ_LEN // 16
    g = Sequential(name="Generator")
    g.add(Input(shape=(LATENT_DIM,)))
    g.add(Dense(base_steps * 256)); g.add(LeakyReLU(0.2)); g.add(Reshape((base_steps, 256)))
    for filters in [256, 128, 64, 32]:
        g.add(UpSampling1D(size=2))
        g.add(Conv1D(filters, kernel_size=15, strides=1, padding="same"))
        g.add(LayerNormalization()); g.add(LeakyReLU(0.2))
    g.add(Conv1D(16, kernel_size=7, padding="same")); g.add(LeakyReLU(0.2))
    g.add(Conv1D(NUM_CHANNELS, kernel_size=5, padding="same", activation="tanh"))
    return g

def _attention_block(x, name="attn"):
    x_norm = LayerNormalization(name=f"{name}_norm")(x)
    attn = MultiHeadAttention(num_heads=ATTN_HEADS, key_dim=ATTN_KEY_DIM,
                              name=f"{name}_mha")(x_norm, x_norm)
    return Add(name=f"{name}_add")([x, attn])

def define_generator_attn():
    """V5: functional, with self-attention (as in train_wgan_v5)."""
    base_steps = SEQ_LEN // 16
    inp = Input(shape=(LATENT_DIM,))
    x = Dense(base_steps * 256)(inp); x = LeakyReLU(0.2)(x); x = Reshape((base_steps, 256))(x)
    x = UpSampling1D(size=2)(x); x = Conv1D(256, 15, padding="same")(x)
    x = LayerNormalization()(x); x = LeakyReLU(0.2)(x)
    x = UpSampling1D(size=2)(x); x = Conv1D(128, 15, padding="same")(x)
    x = LayerNormalization()(x); x = LeakyReLU(0.2)(x)
    x = _attention_block(x, name="g_attn1")
    x = UpSampling1D(size=2)(x); x = Conv1D(64, 15, padding="same")(x)
    x = LayerNormalization()(x); x = LeakyReLU(0.2)(x)
    x = UpSampling1D(size=2)(x); x = Conv1D(32, 15, padding="same")(x)
    x = LayerNormalization()(x); x = LeakyReLU(0.2)(x)
    x = _attention_block(x, name="g_attn2")
    x = Conv1D(16, 7, padding="same")(x); x = LeakyReLU(0.2)(x)
    out = Conv1D(NUM_CHANNELS, 5, padding="same", activation="tanh")(x)
    return Model(inp, out, name="Generator")

def generate_fake_signals(generator, n_total, batch_size=256):
    samples, done = [], 0
    while done < n_total:
        bs = min(batch_size, n_total - done)
        z = tf.random.normal([bs, LATENT_DIM])
        samples.append(generator(z, training=False).numpy())
        done += bs
    return np.concatenate(samples, axis=0).astype(np.float32)

# ========= CNN DISCRIMINATOR (1:1 with the original) =========
def define_cnn_discriminator():
    inp = Input(shape=(SEQ_LEN, NUM_CHANNELS))
    x = Conv1D(32, kernel_size=7, padding="same")(inp)
    x = BatchNormalization()(x); x = LeakyReLU(0.1)(x); x = MaxPooling1D(2)(x)
    x = Conv1D(64, kernel_size=7, padding="same")(x)
    x = BatchNormalization()(x); x = LeakyReLU(0.1)(x); x = MaxPooling1D(2)(x)
    x = Conv1D(128, kernel_size=5, padding="same")(x)
    x = BatchNormalization()(x); x = LeakyReLU(0.1)(x); x = MaxPooling1D(2)(x)
    x = Conv1D(128, kernel_size=5, padding="same")(x)
    x = BatchNormalization()(x); x = LeakyReLU(0.1)(x)
    x = GlobalAveragePooling1D()(x)
    x = Dropout(0.3)(x); x = Dense(64)(x); x = LeakyReLU(0.1)(x); x = Dropout(0.2)(x)
    out = Dense(1, activation="sigmoid")(x)
    m = Model(inp, out, name="CNN_Discriminator")
    m.compile(optimizer=Adam(CNN_LR), loss="binary_crossentropy", metrics=["accuracy"])
    return m

def build_split(real, fake):
    """Same protocol as the original: stratified, random_state=26."""
    X = np.concatenate([real, fake], axis=0)
    y = np.concatenate([np.ones(len(real)), np.zeros(len(fake))]).astype(np.float32)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=2*N_TEST_PER_CLASS, stratify=y, random_state=26)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=2*N_VAL_PER_CLASS, stratify=y_temp, random_state=26)
    return X_train, y_train, X_val, y_val, X_test, y_test

def evaluate_version(name, ckpt, use_attn, real):
    if not os.path.exists(ckpt):
        print(f"[{name}] checkpoint NOT FOUND: {ckpt} - skipping")
        return None
    print(f"\n{'='*60}\n  {name}  ({ckpt})\n{'='*60}")
    gen = define_generator_attn() if use_attn else define_generator_plain()
    gen.load_weights(ckpt)
    fake = generate_fake_signals(gen, len(real))

    Xtr, ytr, Xva, yva, Xte, yte = build_split(real, fake)
    cnn = define_cnn_discriminator()
    es = EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
    cnn.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=CNN_EPOCHS,
            batch_size=CNN_BATCH_SIZE, callbacks=[es], verbose=2)

    p = cnn.predict(Xte, batch_size=CNN_BATCH_SIZE, verbose=0).ravel()
    yhat = (p > 0.5).astype(int)
    acc = accuracy_score(yte.astype(int), yhat)
    auc = roc_auc_score(yte.astype(int), p)
    cm = confusion_matrix(yte.astype(int), yhat)
    print(f"\n  {name} -> CNN acc: {acc*100:.2f}%  AUC: {auc:.4f}")
    print(f"  Confusion [true fake/real x pred fake/real]: {cm.tolist()}")
    return name, acc, auc

def main():
    if not os.path.exists(TFRECORD_PATH):
        print(f"[ERROR] Missing {TFRECORD_PATH}"); return
    n_total = N_TRAIN_PER_CLASS + N_VAL_PER_CLASS + N_TEST_PER_CLASS
    print(f"[*] Loading {n_total} real beats from {TFRECORD_PATH} ...")
    real = load_real_signals(TFRECORD_PATH, n_total)
    print(f"    Shape: {real.shape}, range [{real.min():.3f}, {real.max():.3f}]")

    results = []
    for name, ckpt, use_attn in VERSIONS:
        r = evaluate_version(name, ckpt, use_attn, real)
        if r: results.append(r)

    print("\n" + "="*60)
    print("  SUMMARY CNN two-sample test (V2-V5, one evaluator)")
    print("="*60)
    print(f"{'Version':<8}{'CNN acc':>10}{'AUC':>10}")
    for name, acc, auc in results:
        print(f"{name:<8}{acc*100:>9.2f}%{auc:>10.4f}")

    with open("outputs/cnn_fooling_wszystkie_wersje.csv","w") as f:
        f.write("version,cnn_acc,auc\n")
        for name, acc, auc in results:
            f.write(f"{name},{acc:.4f},{auc:.4f}\n")
    print("\n[*] Saved: outputs/cnn_fooling_wszystkie_wersje.csv")

if __name__ == "__main__":
    main()