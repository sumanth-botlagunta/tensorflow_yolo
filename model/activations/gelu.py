"""GELU."""
import tensorflow as tf

def gelu(x):
    return tf.keras.activations.gelu(x)
