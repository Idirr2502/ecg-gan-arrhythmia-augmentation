import tensorflow as tf


class Discriminator(tf.keras.Model):
    """
    Discriminator (Critic) for TimeGAN adapted to ECG signals.
    Operates on latent sequence H.
    Architecture: Conv1D -> Conv1D -> Conv1D -> Dense
    """

    def __init__(self, args):
        super().__init__()

        self.hidden_dim = args.hidden_dim        # np. 64
        self.max_seq_len = args.max_seq_len      # = 2048

        # latent sequence length after Embedder
        self.latent_seq_len = self.max_seq_len // 4  # 512

        # --- CNN critic on latent space ---
        self.conv1 = tf.keras.layers.Conv1D(
            filters=64,
            kernel_size=5,
            strides=1,
            padding="same"
        )

        self.conv2 = tf.keras.layers.Conv1D(
            filters=128,
            kernel_size=5,
            strides=1,
            padding="same"
        )

        self.conv3 = tf.keras.layers.Conv1D(
            filters=256,
            kernel_size=5,
            strides=1,
            padding="same"
        )

        self.act = tf.keras.layers.LeakyReLU(alpha=0.2)

        # --- projection to scalar per timestep ---
        self.linear = tf.keras.layers.Dense(
            1,
            activation=None
        )

    def call(self, H, training=False):
        """
        H: (batch, 512, hidden_dim)
        Returns:
            Y_hat: (batch, 512, 1)
        """

        x = self.conv1(H)     # (batch, 512, 64)
        x = self.act(x)

        x = self.conv2(x)     # (batch, 512, 128)
        x = self.act(x)

        x = self.conv3(x)     # (batch, 512, 256)
        x = self.act(x)

        Y_hat = self.linear(x)  # (batch, 512, 1)

        return Y_hat
