"""
CSPDarkNetV8 Backbone Implementation.
"""
import tensorflow as tf
import gin
from model.layers.nn_blocks import ConvBN, SPPF
from model.layers.darknet_nn_blocks import C2FStack

@gin.configurable
class CSPDarkNetV8(tf.keras.Model):
    """CSPDarkNetV8 backbone."""
    def __init__(self, depth_multiplier=1.0, width_multiplier=1.0, use_sync_bn=True, **kwargs):
        super().__init__(**kwargs)
        
        base_channels = int(64 * width_multiplier)
        
        self.stem = tf.keras.Sequential([
            ConvBN(base_channels, 3, 2, padding='same', use_sync_bn=use_sync_bn, name='stem_conv1'),
            ConvBN(base_channels * 2, 3, 2, padding='same', use_sync_bn=use_sync_bn, name='stem_conv2')
        ], name='stem')
        
        # P3
        self.stage2 = tf.keras.Sequential([
            C2FStack(base_channels * 2, int(3 * depth_multiplier), shortcut=True, use_sync_bn=use_sync_bn, name='stage2_c2f')
        ], name='stage2')
        
        # P4
        self.stage3 = tf.keras.Sequential([
            ConvBN(base_channels * 4, 3, 2, padding='same', use_sync_bn=use_sync_bn, name='stage3_conv'),
            C2FStack(base_channels * 4, int(6 * depth_multiplier), shortcut=True, use_sync_bn=use_sync_bn, name='stage3_c2f')
        ], name='stage3')
        
        # P5
        self.stage4 = tf.keras.Sequential([
            ConvBN(base_channels * 8, 3, 2, padding='same', use_sync_bn=use_sync_bn, name='stage4_conv'),
            C2FStack(base_channels * 8, int(6 * depth_multiplier), shortcut=True, use_sync_bn=use_sync_bn, name='stage4_c2f')
        ], name='stage4')
        
        # P6
        self.stage5 = tf.keras.Sequential([
            ConvBN(base_channels * 12, 3, 2, padding='same', use_sync_bn=use_sync_bn, name='stage5_conv'),
            C2FStack(base_channels * 12, int(3 * depth_multiplier), shortcut=True, use_sync_bn=use_sync_bn, name='stage5_c2f'),
            SPPF(base_channels * 12, 5, use_sync_bn=use_sync_bn, name='stage5_sppf')
        ], name='stage5')

    def call(self, inputs, training=None):
        x = self.stem(inputs, training=training)
        
        p3 = self.stage2(x, training=training)
        p4 = self.stage3(p3, training=training)
        p5 = self.stage4(p4, training=training)
        p6 = self.stage5(p5, training=training)
        
        return {
            'P3': p4, # Output scales
            'P4': p5,
            'P5': p6
        }
