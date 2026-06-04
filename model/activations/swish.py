"""Swish."""
import tensorflow as tf

def swish(x):
    return tf.keras.activations.swish(x)
