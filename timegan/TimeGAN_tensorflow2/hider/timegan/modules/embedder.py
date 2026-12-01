import tensorflow as tf


class Embedder(tf.keras.Model):
    """
    Embedder for TimeGAN adapted to ECG signals.
    Architecture: Conv1D -> Conv1D -> LSTM -> LSTM
    """

    def __init__(self, args):
        super().__init__()

        self.feature_dim = args.feature_dim        # = 1
        self.hidden_dim = args.hidden_dim          # np. 64
        self.max_seq_len = args.max_seq_len        # = 2048

        # --- CNN: extract local morphology (QRS etc.) ---
        self.conv1 = tf.keras.layers.Conv1D(
            filters=32,
            kernel_size=7,
            strides=2,
            padding="same",
            activation=None
        )

        self.conv2 = tf.keras.layers.Conv1D(
            filters=64,
            kernel_size=7,
            strides=2,
            padding="same",
            activation=None
        )

        self.act = tf.keras.layers.LeakyReLU(alpha=0.2)

        # --- LSTM: model temporal dynamics ---
        self.lstm1 = tf.keras.layers.LSTM(
            128,
            return_sequences=True
        )

        self.lstm2 = tf.keras.layers.LSTM(
            self.hidden_dim,
            return_sequences=True
        )

    def call(self, X, training=False):
        """
        X: (batch, 2048, 1)
        Returns:
            H: (batch, 512, hidden_dim)
        """

        # --- CNN ---
        x = self.conv1(X)        # (batch, 1024, 32)
        x = self.act(x)

        x = self.conv2(x)        # (batch, 512, 64)
        x = self.act(x)

        # --- LSTM ---
        x = self.lstm1(x)        # (batch, 512, 128)
        H = self.lstm2(x)        # (batch, 512, hidden_dim)

        return H