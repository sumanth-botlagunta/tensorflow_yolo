"""YOLOv8Layer (anchor-free generation)."""
import tensorflow as tf

class YOLOv8Layer(tf.keras.layers.Layer):
    def call(self, inputs):
        return inputs
