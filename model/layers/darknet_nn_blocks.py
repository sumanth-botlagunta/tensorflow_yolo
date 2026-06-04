"""
Darknet specific neural network blocks.
"""
import tensorflow as tf
from model.layers.nn_blocks import ConvBN

class DarkResidual(tf.keras.layers.Layer):
    """Standard Darknet Residual Block."""
    def __init__(self, filters, shortcut=True, use_sync_bn=True, **kwargs):
        super().__init__(**kwargs)
        self.shortcut = shortcut
        self.cv1 = ConvBN(filters, 3, 1, padding='same', use_sync_bn=use_sync_bn)
        self.cv2 = ConvBN(filters, 3, 1, padding='same', use_sync_bn=use_sync_bn)

    def call(self, inputs, training=None):
        x = self.cv1(inputs, training=training)
        x = self.cv2(x, training=training)
        if self.shortcut:
            return inputs + x
        return x

class C2FStack(tf.keras.layers.Layer):
    """Cross Stage Partial with 2 features (YOLOv8 C2f)."""
    def __init__(self, filters, num_blocks, shortcut=True, use_sync_bn=True, **kwargs):
        super().__init__(**kwargs)
        self.c = int(filters * 0.5)
        self.cv1 = ConvBN(filters, 1, 1, use_sync_bn=use_sync_bn)
        self.cv2 = ConvBN(filters, 1, 1, use_sync_bn=use_sync_bn)
        self.bottleneck_list = [
            DarkResidual(self.c, shortcut=shortcut, use_sync_bn=use_sync_bn) 
            for _ in range(num_blocks)
        ]

    def call(self, inputs, training=None):
        x = self.cv1(inputs, training=training)
        splits = tf.split(x, 2, axis=-1)
        y = list(splits)
        for bottleneck in self.bottleneck_list:
            y.append(bottleneck(y[-1], training=training))
        out = tf.concat(y, axis=-1)
        return self.cv2(out, training=training)
