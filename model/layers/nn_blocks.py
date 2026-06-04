"""
General Neural Network Blocks for YOLOv8.
"""
import tensorflow as tf

class ConvBN(tf.keras.layers.Layer):
    """Conv2D + BatchNormalization + Activation."""
    def __init__(self, filters, kernel_size=3, strides=1, padding='same', activation='swish', use_sync_bn=True, **kwargs):
        super().__init__(**kwargs)
        self.conv = tf.keras.layers.Conv2D(
            filters, kernel_size, strides, padding=padding, use_bias=False
        )
        if use_sync_bn:
            self.bn = tf.keras.layers.experimental.SyncBatchNormalization(momentum=0.03, epsilon=0.001)
        else:
            self.bn = tf.keras.layers.BatchNormalization(momentum=0.03, epsilon=0.001, fused=True)
            
        if activation == 'swish':
            self.act = tf.keras.activations.swish
        elif activation == 'relu':
            self.act = tf.keras.activations.relu
        else:
            self.act = tf.keras.activations.linear

    def call(self, inputs, training=None):
        x = self.conv(inputs)
        x = self.bn(x, training=training)
        return self.act(x)

class SPPF(tf.keras.layers.Layer):
    """Spatial Pyramid Pooling Fast."""
    def __init__(self, filters, pool_size=5, use_sync_bn=True, **kwargs):
        super().__init__(**kwargs)
        hidden_channels = filters // 2
        self.cv1 = ConvBN(hidden_channels, 1, 1, use_sync_bn=use_sync_bn)
        self.cv2 = ConvBN(filters, 1, 1, use_sync_bn=use_sync_bn)
        self.m = tf.keras.layers.MaxPooling2D(pool_size=pool_size, strides=1, padding='same')

    def call(self, inputs, training=None):
        x = self.cv1(inputs, training=training)
        y1 = self.m(x)
        y2 = self.m(y1)
        y3 = self.m(y2)
        out = tf.concat([x, y1, y2, y3], axis=-1)
        return self.cv2(out, training=training)
