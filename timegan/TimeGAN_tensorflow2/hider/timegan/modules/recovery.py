import tensorflow as tf


class Recovery(tf.keras.Model):
    """
    Recovery (Decoder) for TimeGAN adapted to ECG signals.
    Architecture: Dense -> Reshape -> UpSampling1D -> Conv1D
    """

    def __init__(self, args):
        super().__init__()

        self.hidden_dim = args.hidden_dim      # np. 64
        self.feature_dim = args.feature_dim    # = 1
        self.max_seq_len = args.max_seq_len    # = 2048

        # liczba kroków czasowych po Embedderze:
        # 2048 -> 1024 -> 512
        self.reduced_seq_len = self.max_seq_len // 4  # 512

        # --- project latent sequence ---
        self.dense = tf.keras.layers.Dense(64)

        # --- upsampling path ---
        self.upsample1 = tf.keras.layers.UpSampling1D(size=2)
        self.conv1 = tf.keras.layers.Conv1D(
            filters=64,
            kernel_size=7,
            padding="same",
            activation=None
        )

        self.upsample2 = tf.keras.layers.UpSampling1D(size=2)
        self.conv2 = tf.keras.layers.Conv1D(
            filters=32,
            kernel_size=7,
            padding="same",
            activation=None
        )

        self.act = tf.keras.layers.LeakyReLU(alpha=0.2)

        # --- final reconstruction ---
        self.conv_out = tf.keras.layers.Conv1D(
            filters=self.feature_dim,
            kernel_size=7,
            padding="same",
            activation="tanh"
        )

    def call(self, H, training=False):
        """
        H: (batch, 512, hidden_dim)
        Returns:
            X_tilde: (batch, 2048, 1)
        """

        x = self.dense(H)            # (batch, 512, 64)

        x = self.upsample1(x)        # (batch, 1024, 64)
        x = self.conv1(x)
        x = self.act(x)

        x = self.upsample2(x)        # (batch, 2048, 32)
        x = self.conv2(x)
        x = self.act(x)

        X_tilde = self.conv_out(x)   # (batch, 2048, 1)

        return X_tilde
