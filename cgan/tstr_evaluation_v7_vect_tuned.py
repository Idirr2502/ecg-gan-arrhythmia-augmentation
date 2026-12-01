# -*- coding: utf-8 -*-
"""
TSTR evaluation V3 (VECT) for the final cGAN V7 - signal + R-R vector,
3 scenarios (TSTR / TRTR / HYBRID) at two class granularities (8 MIT-BIH, 5 AAMI).

  TSTR   - Train on Synthetic, Test on Real
  TRTR   - Train on Real, Test on Real (reference)
  HYBRID - train on real + synthetic, test on real

KEY FIX - TWO-STREAM CLASSIFIER:
  Before: Concatenate([Flatten(signal) ~3968 features, R-R 3 features]) -> R-R got lost
  (0.07% of the features) and unnormalized seconds broke the gradient.

  Now:
    - Signal stream: Conv -> Flatten -> Dense(128)  (compact embedding)
    - R-R stream:    Dense(32) -> Dense(32)          (its own MLP)
    - Fusion:        Concatenate([128, 32]) -> R-R is 20% of the features and really matters
    - R-R z-score normalized (statistics from rr_stats.npz, the same as in training)
"""

import os
import sys
import site
import warnings

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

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
    print("[Warn]", e)

import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from tensorflow.keras import Input, Model
from tensorflow.keras.layers import (
    Dense, Conv1D, BatchNormalization, LeakyReLU,
    MaxPooling1D, Dropout, Concatenate,
    Reshape, UpSampling1D, LayerNormalization, Flatten, Lambda
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import Sequence
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    balanced_accuracy_score, cohen_kappa_score
)
from sklearn.utils.class_weight import compute_class_weight

tf.get_logger().setLevel("ERROR")

# ============================================
# CONFIGURATION
# ============================================
SEQ_LEN = 256
NUM_CHANNELS = 2
NUM_CLASSES = 8
RR_DIM = 3
LATENT_DIM = 128

CLASSES_ORDER = ['N', 'L', 'R', 'A', 'V', 'F', '/', 'f']
AAMI_MAPPING = {
    'N': 'N', 'L': 'N', 'R': 'N',
    'A': 'S', 'V': 'V', 'F': 'F',
    '/': 'Q', 'f': 'Q',
}
AAMI_ORDER = ['N', 'S', 'V', 'F', 'Q']
AAMI_IDX = {c: i for i, c in enumerate(AAMI_ORDER)}

SYNTH_PER_CLASS = 5000
SYNTH_BATCH_SIZE = 256
HYBRID_TARGET_PER_CLASS = 5000

CNN_BATCH_SIZE = 128
CNN_EPOCHS = 50
CNN_LR = 1e-3
PATIENCE = 10

MIXUP_ALPHA = 0.2
USE_MIXUP = True

# Embedding sizes in the classifier (signal vs R-R balance)
SIG_EMB_DIM = 128
RR_EMB_DIM = 32

CGAN_CKPT = "outputs/checkpoints_cgan_v7tun_vect/gen_final.weights.h5"
TRAIN_TFRECORD = "data/processed/cgan_vect_datasets/train.tfrecord"
TEST_TFRECORD = "data/processed/cgan_vect_datasets/test.tfrecord"
RR_STATS_PATH = "data/processed/cgan_vect_datasets/rr_stats.npz"
OUTPUT_DIR = "outputs/tstr_evaluation_v7tun_vect"


# ============================================
# R-R STATISTICS
# ============================================
def load_rr_stats(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}. Run data_preparation/dataset_cgan_vect.py first")
    data = np.load(path)
    return data["mean"].astype(np.float32), data["std"].astype(np.float32)

RR_MEAN, RR_STD = load_rr_stats(RR_STATS_PATH)
RR_MEAN_TF = tf.constant(RR_MEAN, dtype=tf.float32)
RR_STD_TF = tf.constant(RR_STD, dtype=tf.float32)
print(f"[*] RR stats: mean={RR_MEAN}, std={RR_STD}")


# ============================================
# LOADING (z-score R-R normalization on load)
# ============================================
def parse_example(example_proto):
    feature_description = {
        'signal': tf.io.FixedLenFeature([SEQ_LEN * NUM_CHANNELS], dtype=tf.float32),
        'label':  tf.io.FixedLenFeature([8], dtype=tf.float32),
        'rr_features': tf.io.FixedLenFeature([RR_DIM], dtype=tf.float32),
    }
    ex = tf.io.parse_single_example(example_proto, feature_description)
    signal = tf.reshape(ex['signal'], (SEQ_LEN, NUM_CHANNELS))
    rr = (ex['rr_features'] - RR_MEAN_TF) / RR_STD_TF
    return signal, rr, ex['label']


def load_tfrecord_to_arrays(path):
    print(f"[*] Loading {path} ...")
    ds = tf.data.TFRecordDataset(path).map(parse_example)
    X_sig_list, X_rr_list, y_list = [], [], []
    for sig, rr, label_onehot in ds.as_numpy_iterator():
        X_sig_list.append(sig)
        X_rr_list.append(rr)
        y_list.append(np.argmax(label_onehot))
    X_sig = np.array(X_sig_list, dtype=np.float32)
    X_rr = np.array(X_rr_list, dtype=np.float32)
    y_8 = np.array(y_list, dtype=np.int32)
    y_aami = np.array([AAMI_IDX[AAMI_MAPPING[CLASSES_ORDER[i]]] for i in y_8])
    print(f"    Loaded {len(X_sig)} samples (signal + RR norm)")
    return X_sig, X_rr, y_8, y_aami


# ============================================
# GENERATOR (must match the training script cgan_vect_v7_tuned.py)
# ============================================
def film_modulation(feat, label, n_filters, name):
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


def generate_synthetic_dataset(generator, n_per_class=5000):
    print(f"\n[*] Generating {n_per_class} synthetic beats per class (signal + RR)")
    X_sig_all, X_rr_all, y_all = [], [], []
    for cls_idx in range(NUM_CLASSES):
        sig_samples, rr_samples = [], []
        n_done = 0
        while n_done < n_per_class:
            bs = min(SYNTH_BATCH_SIZE, n_per_class - n_done)
            z = tf.random.normal([bs, LATENT_DIM])
            label = tf.one_hot([cls_idx] * bs, NUM_CLASSES)
            fake_sig, fake_rr = generator([z, label], training=False)
            sig_samples.append(fake_sig.numpy())
            rr_samples.append(fake_rr.numpy())  # already normalized (the generator was trained on normalized R-R)
            n_done += bs
        X_sig_all.append(np.concatenate(sig_samples, axis=0))
        X_rr_all.append(np.concatenate(rr_samples, axis=0))
        y_all.extend([cls_idx] * n_per_class)
        print(f"    {CLASSES_ORDER[cls_idx]}: {n_per_class}")

    X_sig = np.concatenate(X_sig_all, axis=0).astype(np.float32)
    X_rr = np.concatenate(X_rr_all, axis=0).astype(np.float32)
    y_8 = np.array(y_all, dtype=np.int32)
    y_aami = np.array([AAMI_IDX[AAMI_MAPPING[CLASSES_ORDER[i]]] for i in y_8])

    idx = np.random.permutation(len(X_sig))
    return X_sig[idx], X_rr[idx], y_8[idx], y_aami[idx]


# ============================================
# HYBRID
# ============================================
def build_hybrid_dataset(X_real_sig, X_real_rr, y_real,
                         X_synth_sig, X_synth_rr, y_synth,
                         num_classes, target_per_class=5000, label_names=None):
    print(f"\n[*] HYBRID dataset (target {target_per_class}/class)")
    Xs_parts, Xr_parts, y_parts = [], [], []
    for cls_idx in range(num_classes):
        cls_name = label_names[cls_idx] if label_names else str(cls_idx)
        rm = (y_real == cls_idx)
        sm = (y_synth == cls_idx)
        Xr_s, Xr_r = X_real_sig[rm], X_real_rr[rm]
        Xs_s, Xs_r = X_synth_sig[sm], X_synth_rr[sm]
        n_real = len(Xr_s)
        n_synth = len(Xs_s)

        if n_real >= target_per_class:
            idx = np.random.permutation(n_real)[:target_per_class]
            cs, cr = Xr_s[idx], Xr_r[idx]
            nfr, nfs = target_per_class, 0
        else:
            need = min(target_per_class - n_real, n_synth)
            sidx = np.random.permutation(n_synth)[:need]
            cs = np.concatenate([Xr_s, Xs_s[sidx]], axis=0)
            cr = np.concatenate([Xr_r, Xs_r[sidx]], axis=0)
            nfr, nfs = n_real, need

        Xs_parts.append(cs)
        Xr_parts.append(cr)
        y_parts.extend([cls_idx] * len(cs))
        print(f"    {cls_name}: {nfr} real + {nfs} synth = {len(cs)}")

    X_sig = np.concatenate(Xs_parts, axis=0).astype(np.float32)
    X_rr = np.concatenate(Xr_parts, axis=0).astype(np.float32)
    y = np.array(y_parts, dtype=np.int32)
    idx = np.random.permutation(len(X_sig))
    print(f"    HYBRID total: {len(X_sig)}")
    return X_sig[idx], X_rr[idx], y[idx]


# ============================================
# MIXUP (multi-input, intra-class)
# ============================================
class MixupGenerator(Sequence):
    def __init__(self, X_sig, X_rr, y, batch_size=128, alpha=0.2, shuffle=True,
                 num_classes=8, use_mixup=True):
        self.X_sig = X_sig
        self.X_rr = X_rr
        self.y = y
        self.batch_size = batch_size
        self.alpha = alpha
        self.shuffle = shuffle
        self.use_mixup = use_mixup
        self.num_classes = num_classes
        self.n = len(X_sig)
        self.indices = np.arange(self.n)
        self.indices_per_class = {c: np.where(y == c)[0] for c in range(num_classes)}
        if shuffle:
            np.random.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(self.n / self.batch_size))

    def __getitem__(self, idx):
        bidx = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        Xb_sig = self.X_sig[bidx].copy()
        Xb_rr = self.X_rr[bidx].copy()
        yb = self.y[bidx].copy()
        if not self.use_mixup:
            return [Xb_sig, Xb_rr], yb

        Xm_sig = np.zeros_like(Xb_sig)
        Xm_rr = np.zeros_like(Xb_rr)
        for i, (xs, xr, c) in enumerate(zip(Xb_sig, Xb_rr, yb)):
            same = self.indices_per_class[c]
            if len(same) < 2:
                Xm_sig[i], Xm_rr[i] = xs, xr
                continue
            p = np.random.choice(same)
            lam = np.random.beta(self.alpha, self.alpha)
            lam = max(lam, 1 - lam)
            Xm_sig[i] = lam * xs + (1 - lam) * self.X_sig[p]
            Xm_rr[i] = lam * xr + (1 - lam) * self.X_rr[p]
        return [Xm_sig, Xm_rr], yb

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)


# ============================================
# TWO-STREAM CLASSIFIER (balanced dimensions)
# ============================================
def define_cnn_classifier(num_classes):
    inp_sig = Input(shape=(SEQ_LEN, NUM_CHANNELS), name="signal_input")
    inp_rr = Input(shape=(RR_DIM,), name="rr_input")

    # --- Signal stream ---
    x = Conv1D(32, 7, padding="same")(inp_sig)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.1)(x)
    x = MaxPooling1D(2)(x)
    x = Dropout(0.2)(x)

    x = Conv1D(64, 5, padding="same")(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.1)(x)
    x = MaxPooling1D(2)(x)
    x = Dropout(0.25)(x)

    x = Conv1D(128, 5, padding="same")(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.1)(x)
    x = MaxPooling1D(2)(x)
    x = Dropout(0.25)(x)

    x = Flatten()(x)
    sig_emb = Dense(SIG_EMB_DIM)(x)
    sig_emb = LeakyReLU(0.1)(sig_emb)
    sig_emb = Dropout(0.3)(sig_emb)

    # --- R-R stream (own MLP) ---
    r = Dense(RR_EMB_DIM)(inp_rr)
    r = LeakyReLU(0.1)(r)
    r = Dense(RR_EMB_DIM)(r)
    r = LeakyReLU(0.1)(r)

    # --- Balanced fusion: 128 vs 32 (R-R = 20% of the features) ---
    fused = Concatenate(name="balanced_fusion")([sig_emb, r])
    fused = Dense(64)(fused)
    fused = LeakyReLU(0.1)(fused)
    fused = Dropout(0.2)(fused)
    out = Dense(num_classes, activation="softmax")(fused)

    model = Model([inp_sig, inp_rr], out, name=f"DualStream_CNN_{num_classes}cls")
    model.compile(optimizer=Adam(CNN_LR),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


# ============================================
# TRAIN AND EVAL
# ============================================
def train_and_eval_cnn(X_tr_sig, X_tr_rr, y_train,
                       X_te_sig, X_te_rr, y_test,
                       num_classes, label_names, scenario_name, use_mixup=True):
    print("\n" + "=" * 70)
    print(" ", scenario_name, "-", num_classes, "classes")
    print("=" * 70)

    train_counts = np.bincount(y_train, minlength=num_classes)
    print(f"  Train: {len(X_tr_sig)} | distribution: {train_counts.tolist()}")

    cw_values = compute_class_weight('balanced', classes=np.arange(num_classes), y=y_train)
    class_weights_dict = dict(zip(np.arange(num_classes), cw_values))

    n_val = int(0.1 * len(X_tr_sig))
    idx = np.random.permutation(len(X_tr_sig))
    tr, va = idx[n_val:], idx[:n_val]
    Xtr_s, Xtr_r, ytr = X_tr_sig[tr], X_tr_rr[tr], y_train[tr]
    Xva_s, Xva_r, yva = X_tr_sig[va], X_tr_rr[va], y_train[va]

    cnn = define_cnn_classifier(num_classes)
    print(f"  CNN params: {cnn.count_params():,}")

    train_gen = MixupGenerator(Xtr_s, Xtr_r, ytr, batch_size=CNN_BATCH_SIZE,
                               alpha=MIXUP_ALPHA, shuffle=True,
                               num_classes=num_classes, use_mixup=use_mixup)

    es = EarlyStopping(monitor="val_loss", patience=PATIENCE,
                       restore_best_weights=True, verbose=1, mode='min')

    # class_weight only when the set is imbalanced (TRTR)
    counts = np.bincount(ytr, minlength=num_classes)
    is_balanced = counts.max() / max(counts.min(), 1) < 1.5
    fit_kwargs = {'epochs': CNN_EPOCHS, 'callbacks': [es], 'verbose': 2,
                  'validation_data': ([Xva_s, Xva_r], yva)}
    if not is_balanced:
        fit_kwargs['class_weight'] = class_weights_dict
        print("  class_weight: YES (imbalanced)")
    else:
        print("  class_weight: NO (balanced)")
    if use_mixup:
        print(f"  Mixup: YES (intra-class, alpha={MIXUP_ALPHA})")

    cnn.fit(train_gen, **fit_kwargs)

    y_pred = np.argmax(cnn.predict([X_te_sig, X_te_rr], batch_size=CNN_BATCH_SIZE, verbose=0), axis=1)

    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    kappa = cohen_kappa_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    f1_per_class = f1_score(y_test, y_pred, average=None, labels=list(range(num_classes)), zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=list(range(num_classes)))

    print("\n  RESULTS:")
    print(f"    Accuracy:          {acc:.4f}")
    print(f"    Balanced Accuracy: {bal_acc:.4f}")
    print(f"    Cohen's Kappa:     {kappa:.4f}")
    print(f"    F1 macro:          {f1_macro:.4f}")
    print(f"    F1 weighted:       {f1_weighted:.4f}")
    print("\n  F1 per class:")
    for i, name in enumerate(label_names):
        print(f"    {name}: {f1_per_class[i]:.4f}")
    print("\n  Confusion matrix (rows=true):")
    print("        " + " ".join(f"{n:>7}" for n in label_names))
    for i, n in enumerate(label_names):
        print(f"    {n:>4}" + " ".join(f"{v:>7}" for v in cm[i]))
    print("\n  Classification report:")
    print(classification_report(y_test, y_pred, labels=list(range(num_classes)),
                                target_names=label_names, digits=3, zero_division=0))

    return {'accuracy': acc, 'balanced_accuracy': bal_acc, 'cohen_kappa': kappa,
            'f1_macro': f1_macro, 'f1_weighted': f1_weighted, 'f1_per_class': f1_per_class,
            'confusion_matrix': cm, 'num_classes': num_classes, 'label_names': label_names,
            'scenario': scenario_name}


# ============================================
# PLOTS
# ============================================
def plot_confusion_heatmap(results, output_path, keys):
    n = len(keys)
    fig, axs = plt.subplots(1, n, figsize=(8 * n, 7))
    if n == 1:
        axs = [axs]
    for ax, (key, name) in zip(axs, keys):
        res = results.get(key)
        if not res:
            ax.set_visible(False)
            continue
        cm = res['confusion_matrix'].astype(float)
        labels = res['label_names']
        rs = cm.sum(axis=1, keepdims=True)
        rs[rs == 0] = 1
        cmn = cm / rs
        ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel('predicted')
        ax.set_ylabel('true')
        ax.set_title(f"{name}\nAcc={res['accuracy']:.3f}, BalAcc={res['balanced_accuracy']:.3f}, F1m={res['f1_macro']:.3f}", fontsize=10)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{res['confusion_matrix'][i,j]}\n({cmn[i,j]:.2f})",
                        ha="center", va="center",
                        color="white" if cmn[i, j] > 0.5 else "black", fontsize=7)
    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"\n[*] Confusion: {output_path}")


def plot_f1_per_class_3scenarios(results, output_path):
    fig, axs = plt.subplots(1, 2, figsize=(18, 6))
    for col, nk in enumerate(['8', '5']):
        ax = axs[col]
        tstr, trtr, hybrid = results.get('tstr_' + nk), results.get('trtr_' + nk), results.get('hybrid_' + nk)
        if not (tstr and trtr and hybrid):
            continue
        labels = tstr['label_names']
        x = np.arange(len(labels))
        w = 0.27
        b1 = ax.bar(x - w, tstr['f1_per_class'], w, label='TSTR', color='orange')
        b2 = ax.bar(x, trtr['f1_per_class'], w, label='TRTR', color='steelblue')
        b3 = ax.bar(x + w, hybrid['f1_per_class'], w, label='HYBRID', color='green')
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel('F1')
        ax.set_title(f'F1 per class - {nk} classes')
        ax.set_ylim([0, 1])
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(axis='y', alpha=0.3)
        for bars in [b1, b2, b3]:
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.2f}",
                        ha='center', va='bottom', fontsize=7)
    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"[*] F1 per class: {output_path}")


def print_final_summary(results):
    print("\n" + "=" * 88)
    print("                    SUMMARY TSTR EVAL V3 (VECT)")
    print("=" * 88)
    print(f"\n  Two-stream CNN (signal {SIG_EMB_DIM} + RR {RR_EMB_DIM}), Mixup alpha={MIXUP_ALPHA}")
    print("\n{:<30}{:>7}{:>10}{:>10}{:>10}{:>10}{:>10}".format(
        "Scenario", "Classes", "Acc", "BalAcc", "Kappa", "F1m", "F1w"))
    print("-" * 87)
    for key, name in [('tstr_8', 'TSTR 8-class'), ('trtr_8', 'TRTR 8-class'),
                      ('hybrid_8', 'HYBRID 8-class'), ('tstr_5', 'TSTR AAMI'),
                      ('trtr_5', 'TRTR AAMI'), ('hybrid_5', 'HYBRID AAMI')]:
        r = results.get(key)
        if r:
            print("  {:<28}{:>5}{:>10.4f}{:>10.4f}{:>10.4f}{:>10.4f}{:>10.4f}".format(
                name, r['num_classes'], r['accuracy'], r['balanced_accuracy'],
                r['cohen_kappa'], r['f1_macro'], r['f1_weighted']))

    print("\n" + "=" * 88)
    print("  RATIOS")
    print("=" * 88)
    for nk in ['8', '5']:
        tstr, trtr, hybrid = results.get('tstr_' + nk), results.get('trtr_' + nk), results.get('hybrid_' + nk)
        if not (tstr and trtr):
            continue
        lbl = "8-class" if nk == '8' else "AAMI 5-class"
        print(f"\n  {lbl}:")
        print(f"    TSTR/TRTR  F1m: {tstr['f1_macro']/max(trtr['f1_macro'],1e-6):.3f}  "
              f"BalAcc: {tstr['balanced_accuracy']/max(trtr['balanced_accuracy'],1e-6):.3f}")
        if hybrid:
            r_f1 = hybrid['f1_macro']/max(trtr['f1_macro'],1e-6)
            print(f"    HYBRID/TRTR F1m: {r_f1:.3f}  "
                  f"BalAcc: {hybrid['balanced_accuracy']/max(trtr['balanced_accuracy'],1e-6):.3f}")
            if r_f1 > 1.0:
                print("      [SUCCESS] Augmentation improves the classifier")


# ============================================
# MAIN
# ============================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("=" * 88)
    print("  TSTR EVAL V3 (VECT) - two-stream CNN + R-R z-score")
    print("=" * 88)

    for p in [CGAN_CKPT, TRAIN_TFRECORD, TEST_TFRECORD, RR_STATS_PATH]:
        if not os.path.exists(p):
            print("ERROR: missing", p)
            return

    X_tr_sig, X_tr_rr, y8_tr, ya_tr = load_tfrecord_to_arrays(TRAIN_TFRECORD)
    X_te_sig, X_te_rr, y8_te, ya_te = load_tfrecord_to_arrays(TEST_TFRECORD)

    print("\n[*] Loading the generator...")
    generator = define_generator()
    generator.load_weights(CGAN_CKPT)

    X_s_sig, X_s_rr, y8_s, ya_s = generate_synthetic_dataset(generator, SYNTH_PER_CLASS)

    X_h8_sig, X_h8_rr, y8_h = build_hybrid_dataset(
        X_tr_sig, X_tr_rr, y8_tr, X_s_sig, X_s_rr, y8_s,
        8, HYBRID_TARGET_PER_CLASS, CLASSES_ORDER)
    X_h5_sig, X_h5_rr, ya_h = build_hybrid_dataset(
        X_tr_sig, X_tr_rr, ya_tr, X_s_sig, X_s_rr, ya_s,
        5, HYBRID_TARGET_PER_CLASS, AAMI_ORDER)

    results = {}
    print("\n### 1/6 TSTR 8-class ###")
    results['tstr_8'] = train_and_eval_cnn(X_s_sig, X_s_rr, y8_s, X_te_sig, X_te_rr, y8_te,
                                           8, CLASSES_ORDER, "TSTR 8-class", USE_MIXUP)
    print("\n### 2/6 TRTR 8-class ###")
    results['trtr_8'] = train_and_eval_cnn(X_tr_sig, X_tr_rr, y8_tr, X_te_sig, X_te_rr, y8_te,
                                           8, CLASSES_ORDER, "TRTR 8-class", USE_MIXUP)
    print("\n### 3/6 HYBRID 8-class ###")
    results['hybrid_8'] = train_and_eval_cnn(X_h8_sig, X_h8_rr, y8_h, X_te_sig, X_te_rr, y8_te,
                                             8, CLASSES_ORDER, "HYBRID 8-class", USE_MIXUP)
    print("\n### 4/6 TSTR AAMI ###")
    results['tstr_5'] = train_and_eval_cnn(X_s_sig, X_s_rr, ya_s, X_te_sig, X_te_rr, ya_te,
                                           5, AAMI_ORDER, "TSTR AAMI", USE_MIXUP)
    print("\n### 5/6 TRTR AAMI ###")
    results['trtr_5'] = train_and_eval_cnn(X_tr_sig, X_tr_rr, ya_tr, X_te_sig, X_te_rr, ya_te,
                                           5, AAMI_ORDER, "TRTR AAMI", USE_MIXUP)
    print("\n### 6/6 HYBRID AAMI ###")
    results['hybrid_5'] = train_and_eval_cnn(X_h5_sig, X_h5_rr, ya_h, X_te_sig, X_te_rr, ya_te,
                                             5, AAMI_ORDER, "HYBRID AAMI", USE_MIXUP)

    plot_confusion_heatmap(results, os.path.join(OUTPUT_DIR, "confusion_8class.png"),
                           [('tstr_8', 'TSTR 8-class'), ('trtr_8', 'TRTR 8-class'), ('hybrid_8', 'HYBRID 8-class')])
    plot_confusion_heatmap(results, os.path.join(OUTPUT_DIR, "confusion_5class.png"),
                           [('tstr_5', 'TSTR AAMI'), ('trtr_5', 'TRTR AAMI'), ('hybrid_5', 'HYBRID AAMI')])
    plot_f1_per_class_3scenarios(results, os.path.join(OUTPUT_DIR, "f1_per_class.png"))
    print_final_summary(results)
    print("\n[*] Results in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
