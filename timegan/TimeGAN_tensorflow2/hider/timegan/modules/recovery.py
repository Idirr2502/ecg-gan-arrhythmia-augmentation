# modules/recovery.py
import tensorflow as tf

class Recovery(tf.keras.Model):
    def __init__(self, args):
        super().__init__()
        self.hidden_dim = args.hidden_dim      
        self.feature_dim = args.feature_dim    
        
        self.deconv1 = tf.keras.layers.Conv1DTranspose(filters=self.hidden_dim, kernel_size=4, strides=2, padding='same')
        self.deconv2 = tf.keras.layers.Conv1DTranspose(filters=self.hidden_dim, kernel_size=4, strides=2, padding='same')

        self.act = tf.keras.layers.LeakyReLU(alpha=0.2)
        self.conv_out = tf.keras.layers.Conv1D(filters=self.feature_dim, kernel_size=4, padding="same", activation='tanh')

    def call(self, H, training=False):
        x = self.deconv1(H)      # (batch, 64, hidden) -> (batch, 128, hidden)
        x = self.act(x)
        x = self.deconv2(x)      # (batch, 128, hidden) -> (batch, 256, hidden)
        x = self.act(x)
        X_tilde = self.conv_out(x)
        return X_tilde