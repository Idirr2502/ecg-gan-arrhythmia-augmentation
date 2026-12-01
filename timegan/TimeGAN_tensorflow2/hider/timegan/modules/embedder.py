import tensorflow as tf

class Embedder(tf.keras.Model):
    def __init__(self, args):
        super().__init__()
        self.hidden_dim = args.hidden_dim
        # Change: kernel_size=4 prevents checkerboard artifacts with strides=2
        self.conv1 = tf.keras.layers.Conv1D(filters=self.hidden_dim, kernel_size=4, strides=2, padding="same")
        self.conv2 = tf.keras.layers.Conv1D(filters=self.hidden_dim, kernel_size=4, strides=2, padding="same")
        self.act = tf.keras.layers.LeakyReLU(alpha=0.2)
        self.rnn = tf.keras.layers.GRU(self.hidden_dim, return_sequences=True)

    def call(self, X, training=False):
        x = self.conv1(X)
        x = self.act(x)
        x = self.conv2(x)
        x = self.act(x)
        H = self.rnn(x)
        return H