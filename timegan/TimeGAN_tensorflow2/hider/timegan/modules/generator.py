import tensorflow as tf


class Generator(tf.keras.Model):
    """
    Generator for TimeGAN adapted to ECG signals.
    Generates latent sequence H_hat from noise Z.
    Architecture: LSTM -> LSTM -> Dense
    """

    def __init__(self, args):
        super().__init__()

        self.z_dim = args.z_dim                # np. 64
        self.hidden_dim = args.hidden_dim      # np. 64
        self.max_seq_len = args.max_seq_len    # = 2048

        # after Embedder: 2048 -> 1024 -> 512
        self.latent_seq_len = self.max_seq_len // 4  # 512

        # --- temporal modeling ---
        self.lstm1 = tf.keras.layers.LSTM(
            128,
            return_sequences=True
        )

        self.lstm2 = tf.keras.layers.LSTM(
            self.hidden_dim,
            return_sequences=True
        )

        # --- project to latent space ---
        self.linear = tf.keras.layers.Dense(
            self.hidden_dim,
            activation=None
        )

    def call(self, Z, training=False):
        """
        Z: (batch, 512, z_dim)
        Returns:
            E: (batch, 512, hidden_dim)
        """

        x = self.lstm1(Z)     # (batch, 512, 128)
        x = self.lstm2(x)     # (batch, 512, hidden_dim)

        E = self.linear(x)    # (batch, 512, hidden_dim)

        return E
