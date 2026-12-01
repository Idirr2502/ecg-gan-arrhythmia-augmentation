import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from dataset import parse_example, SEGMENT_LEN, NUM_CHANNELS

from TimeGAN_tensorflow2.hider.timegan.timegan import train_timegan as tg_train


def load_dataset(tfrecord_path):
    """Load ECG segments as (2048, 1) sequences."""

    raw_dataset = tf.data.TFRecordDataset(tfrecord_path)
    ds = raw_dataset.map(parse_example)

    sequences = []
    lengths = []

    for seg in ds:
        arr = seg.numpy()[:, :1]      # <<< TYLKO 1 KANAŁ
        sequences.append(arr)
        lengths.append([SEGMENT_LEN])  # [2048]

    print("[INFO] Loaded segments:", len(sequences))
    print("[INFO] Shape of 1st seq:", sequences[0].shape)

    return sequences, lengths


def run_timegan(tfrecord_path):

    # 1. Load ECG
    ori_data, ori_time = load_dataset(tfrecord_path)

    # 2. Args for TimeGAN
    class Args:
        # --- model ---
        module_name = 'lstm'     # ignorowane, ale OK
        hidden_dim = 64
        z_dim = 64
        feature_dim = 1
        max_seq_len = SEGMENT_LEN  # 2048

        # --- training ---
        batch_size = 32
        embedding_iterations = 800
        supervised_iterations = 250
        joint_iterations = 1200

        # --- misc ---
        eta = 0.1
        gen_type = 'gan'
        optimizer = 'adam'
        epsilon = 1e-8

        # --- unused / legacy ---
        num_layers = 2
        dp_lr = 0.15
        use_dpsgd = False

        exp_name = "timegan_ecg_convlstm"

    args = Args()

    print("[INFO] Running TimeGAN-ConvLSTM for ECG...")
    generated_data, log_dir = tg_train(ori_data, ori_time, args)

    print("[INFO] Generated samples:", len(generated_data))
    print("[INFO] Generated shape:", generated_data[0].shape)

    # --- Plot generated ECGs ---
    n = min(5, len(generated_data))
    plt.figure(figsize=(12, 2 * n))

    for i in range(n):
        plt.subplot(n, 1, i + 1)
        plt.plot(generated_data[i].squeeze())
        plt.title(f"Generated ECG #{i + 1}")
        plt.tight_layout()

    plt.show()

    return log_dir


if __name__ == "__main__":
    run_timegan("ekg_segments_2channel.tfrecord")
