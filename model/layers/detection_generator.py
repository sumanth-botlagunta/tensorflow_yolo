"""Base detection generator."""
import tensorflow as tf

class DetectionGenerator(tf.keras.layers.Layer):
    def call(self, inputs):
        return inputs
