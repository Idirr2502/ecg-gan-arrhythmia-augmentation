import tensorflow as tf

class Discriminator(tf.keras.Model):
    def __init__(self, args):
        super().__init__()
        self.hidden_dim = args.hidden_dim        
        # ZWYKLE GRU (Zadnego Bidirectional!)
        self.rnn1 = tf.keras.layers.GRU(self.hidden_dim, return_sequences=True)
        self.rnn2 = tf.keras.layers.GRU(self.hidden_dim, return_sequences=True)
        self.linear = tf.keras.layers.Dense(1, activation=None)

    def call(self, H, training=False):
        x = self.rnn1(H)
        x = self.rnn2(x)
        Y_hat = self.linear(x)
        return Y_hat