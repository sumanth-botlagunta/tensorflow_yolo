"""
PANet with C2F blocks (YOLOv8 Neck).
"""
import tensorflow as tf
from model.layers.nn_blocks import ConvBN
from model.layers.darknet_nn_blocks import C2FStack

class PANetC2F(tf.keras.layers.Layer):
    """PANet Neck with C2F blocks."""
    def __init__(self, depth_multiplier=1.0, width_multiplier=1.0, use_sync_bn=True, **kwargs):
        super().__init__(**kwargs)
        base_channels = int(64 * width_multiplier)
        
        self.up_p5 = tf.keras.layers.UpSampling2D(2, interpolation='nearest')
        self.c2f_p4 = C2FStack(base_channels * 8, int(3 * depth_multiplier), shortcut=False, use_sync_bn=use_sync_bn)
        
        self.up_p4 = tf.keras.layers.UpSampling2D(2, interpolation='nearest')
        self.c2f_p3 = C2FStack(base_channels * 4, int(3 * depth_multiplier), shortcut=False, use_sync_bn=use_sync_bn)
        
        self.down_p3 = ConvBN(base_channels * 4, 3, 2, padding='same', use_sync_bn=use_sync_bn)
        self.c2f_n4 = C2FStack(base_channels * 8, int(3 * depth_multiplier), shortcut=False, use_sync_bn=use_sync_bn)
        
        self.down_p4 = ConvBN(base_channels * 8, 3, 2, padding='same', use_sync_bn=use_sync_bn)
        self.c2f_n5 = C2FStack(base_channels * 12, int(3 * depth_multiplier), shortcut=False, use_sync_bn=use_sync_bn)

    def call(self, inputs, training=None):
        p3, p4, p5 = inputs['P3'], inputs['P4'], inputs['P5']
        
        # Top-down
        up_p5 = self.up_p5(p5)
        concat_p4 = tf.concat([up_p5, p4], axis=-1)
        p4_out = self.c2f_p4(concat_p4, training=training)
        
        up_p4 = self.up_p4(p4_out)
        concat_p3 = tf.concat([up_p4, p3], axis=-1)
        p3_out = self.c2f_p3(concat_p3, training=training)
        
        # Bottom-up
        down_p3 = self.down_p3(p3_out, training=training)
        concat_n4 = tf.concat([down_p3, p4_out], axis=-1)
        n4_out = self.c2f_n4(concat_n4, training=training)
        
        down_n4 = self.down_p4(n4_out, training=training)
        concat_n5 = tf.concat([down_n4, p5], axis=-1)
        n5_out = self.c2f_n5(concat_n5, training=training)
        
        return {
            'P3': p3_out,
            'P4': n4_out,
            'P5': n5_out
        }
