import tensorflow as tf


class Supervisor(tf.keras.Model):
    """
    Supervisor for TimeGAN adapted to ECG signals.
    Models temporal dynamics in latent space.
    Architecture: LSTM -> LSTM -> Dense
    """

    def __init__(self, args):
        super().__init__()

        self.hidden_dim = args.hidden_dim        # np. 64
        self.max_seq_len = args.max_seq_len      # = 2048

        # latent sequence length after Embedder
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

        # --- output projection ---
        self.linear = tf.keras.layers.Dense(
            self.hidden_dim,
            activation=None
        )

    def call(self, H, training=False):
        """
        H: (batch, 512, hidden_dim)
        Returns:
            S: (batch, 512, hidden_dim)
        """

        x = self.lstm1(H)     # (batch, 512, 128)
        x = self.lstm2(x)     # (batch, 512, hidden_dim)

        S = self.linear(x)    # (batch, 512, hidden_dim)

        return S
