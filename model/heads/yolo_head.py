"""
Decoupled YOLOv8 Head with DFL, Polygon, and Distance branches.
Following the architecture in IMG_1942.pdf and MDPI Poly-YOLOv8 research.
"""
import tensorflow as tf
import numpy as np
from model.layers.nn_blocks import ConvBN

class DFL(tf.keras.layers.Layer):
    """Distribution Focal Loss decoder."""
    def __init__(self, reg_max=16, **kwargs):
        super().__init__(**kwargs)
        self.reg_max = reg_max
        self.proj = tf.keras.layers.Dense(1, use_bias=False)
        
    def build(self, input_shape):
        weights = tf.range(self.reg_max, dtype=tf.float32)
        weights = tf.reshape(weights, (self.reg_max, 1))
        self.proj.build((None, self.reg_max))
        self.proj.set_weights([weights])
        self.proj.trainable = False

    def call(self, inputs):
        B, H, W = tf.shape(inputs)[0], tf.shape(inputs)[1], tf.shape(inputs)[2]
        x = tf.reshape(inputs, (B, H, W, 4, self.reg_max))
        x = tf.nn.softmax(x, axis=-1)
        return self.proj(x)[..., 0]

class YOLOv8DecoupledHead(tf.keras.layers.Layer):
    """
    Decoupled detection head with optional polygon and distance branches.
    """
    def __init__(self, num_classes=80, reg_max=16, 
                 num_angles=36, use_distance=False, 
                 use_sync_bn=True, use_smart_bias=True, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.reg_max = reg_max
        self.num_angles = num_angles
        self.use_distance = use_distance
        self.use_smart_bias = use_smart_bias
        
        self.box_layers = {}
        self.cls_layers = {}
        self.poly_layers = {}
        self.dist_layers = {}
        
        # Channels based on YOLOv8 variant
        self.c2 = max(64, 4 * reg_max)
        self.c3 = max(64, num_classes)
        self.c_poly = max(64, num_angles * 2) # Radii + Confidences
        self.c_dist = 64

        for scale in ['P3', 'P4', 'P5']:
            # Box branch
            self.box_layers[scale] = tf.keras.Sequential([
                ConvBN(self.c2, 3, 1, padding='same', use_sync_bn=use_sync_bn, name=f'box_{scale}_conv1'),
                ConvBN(self.c2, 3, 1, padding='same', use_sync_bn=use_sync_bn, name=f'box_{scale}_conv2'),
                tf.keras.layers.Conv2D(4 * reg_max, 1, 1, use_bias=True, name=f'box_{scale}_final')
            ], name=f'box_branch_{scale}')
            
            # Cls branch
            self.cls_layers[scale] = tf.keras.Sequential([
                ConvBN(self.c3, 3, 1, padding='same', use_sync_bn=use_sync_bn, name=f'cls_{scale}_conv1'),
                ConvBN(self.c3, 3, 1, padding='same', use_sync_bn=use_sync_bn, name=f'cls_{scale}_conv2'),
                tf.keras.layers.Conv2D(num_classes, 1, 1, use_bias=True, name=f'cls_{scale}_final')
            ], name=f'cls_branch_{scale}')
            
            # Polygon branch (radii + vertex confidence + angle offsets)
            # Output: [B, H, W, num_angles * 3] 
            # 3 values per angle: distance, confidence, angle_offset
            self.poly_layers[scale] = tf.keras.Sequential([
                ConvBN(self.c_poly, 3, 1, padding='same', use_sync_bn=use_sync_bn, name=f'poly_{scale}_conv1'),
                ConvBN(self.c_poly, 3, 1, padding='same', use_sync_bn=use_sync_bn, name=f'poly_{scale}_conv2'),
                tf.keras.layers.Conv2D(num_angles * 3, 1, 1, use_bias=True, name=f'poly_{scale}_final')
            ], name=f'poly_branch_{scale}')
            
            if self.use_distance:
                # Distance estimation branch
                self.dist_layers[scale] = tf.keras.Sequential([
                    ConvBN(self.c_dist, 3, 1, padding='same', use_sync_bn=use_sync_bn, name=f'dist_{scale}_conv1'),
                    tf.keras.layers.Conv2D(1, 1, 1, use_bias=True, name=f'dist_{scale}_final')
                ], name=f'dist_branch_{scale}')

    def build(self, input_shape):
        """Implement Smart Bias Initialization."""
        super().build(input_shape)
        if self.use_smart_bias:
            prior_prob = 0.01
            bias_init = -np.log((1 - prior_prob) / prior_prob)
            
            for scale in ['P3', 'P4', 'P5']:
                # Cls bias
                cls_conv = self.cls_layers[scale].layers[-1]
                if hasattr(cls_conv, 'bias') and cls_conv.bias is not None:
                    cls_conv.bias.assign(tf.fill(cls_conv.bias.shape, bias_init))
                
                # Box bias
                box_conv = self.box_layers[scale].layers[-1]
                if hasattr(box_conv, 'bias') and box_conv.bias is not None:
                    box_conv.bias.assign(tf.fill(box_conv.bias.shape, 1.0))
                    
                # Poly bias (confidence part)
                poly_conv = self.poly_layers[scale].layers[-1]
                if hasattr(poly_conv, 'bias') and poly_conv.bias is not None:
                    # Initialize vertex confidence bias with prior_prob
                    b = poly_conv.bias.numpy()
                    # 0:num_angles = distance, num_angles:2*num_angles = confidence, 2*num_angles:3*num_angles = angle_offset
                    b[self.num_angles : 2 * self.num_angles] = bias_init
                    poly_conv.bias.assign(b)

    def call(self, inputs, training=None):
        outputs = {}
        for scale in ['P3', 'P4', 'P5']:
            x = inputs[scale]
            box_out = self.box_layers[scale](x, training=training)
            cls_out = self.cls_layers[scale](x, training=training)
            poly_out = self.poly_layers[scale](x, training=training)
            
            scale_outputs = {
                'box': box_out,
                'cls': cls_out,
                'poly': poly_out
            }
            
            if self.use_distance:
                scale_outputs['dist'] = self.dist_layers[scale](x, training=training)
                
            outputs[scale] = scale_outputs
        return outputs
