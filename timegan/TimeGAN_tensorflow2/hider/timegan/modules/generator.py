import tensorflow as tf

class Generator(tf.keras.Model):
    def __init__(self, args):
        super().__init__()
        self.hidden_dim = args.hidden_dim       
        self.rnn1 = tf.keras.layers.GRU(self.hidden_dim, return_sequences=True)
        self.rnn2 = tf.keras.layers.GRU(self.hidden_dim, return_sequences=True)
        self.linear = tf.keras.layers.Dense(self.hidden_dim, activation=None)

    def call(self, Z, training=False):
        x = self.rnn1(Z)
        x = self.rnn2(x)
        E = self.linear(x) 
        return E