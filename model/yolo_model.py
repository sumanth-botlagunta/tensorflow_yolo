"""
Top-level YOLOv8 Model.
"""
import tensorflow as tf
from model.backbones.darknet import CSPDarkNetV8
from model.decoders.yolo import PANetC2F
from model.heads.yolo_head import YOLOv8DecoupledHead

class YOLOv8Model(tf.keras.Model):
    """Complete YOLOv8 Model."""
    def __init__(self, params, **kwargs):
        super().__init__(**kwargs)
        self.params = params
        
        variant = params['model']['variant']
        # Extract multipliers from official YOLOv8 spec
        # variant: [depth, width, max_channels]
        # n: [0.33, 0.25, 1024]
        # s: [0.33, 0.50, 1024]
        # m: [0.67, 0.75, 768]
        # l: [1.00, 1.00, 512]
        # x: [1.00, 1.25, 512]
        m_map = {
            'n': (0.33, 0.25),
            's': (0.33, 0.50),
            'm': (0.67, 0.75),
            'l': (1.00, 1.00),
            'x': (1.00, 1.25)
        }
        d_mult, w_mult = m_map.get(variant, (0.67, 0.75))
        
        use_sync_bn = params['model']['backbone']['use_sync_bn']
        num_classes = params['model']['num_classes']
        reg_max = params['model']['head']['reg_max']
        
        self.backbone = CSPDarkNetV8(
            depth_multiplier=d_mult, 
            width_multiplier=w_mult, 
            use_sync_bn=use_sync_bn
        )
        
        self.neck = PANetC2F(
            depth_multiplier=d_mult,
            width_multiplier=w_mult,
            use_sync_bn=use_sync_bn
        )
        
        self.head = YOLOv8DecoupledHead(
            num_classes=num_classes,
            reg_max=reg_max,
            num_angles=params['model'].get('polygon', {}).get('num_angles', 36),
            use_distance=params['model'].get('distance', {}).get('enabled', False),
            use_sync_bn=use_sync_bn,
            use_smart_bias=params['model']['head']['use_smart_bias']
        )

    def call(self, inputs, training=None):
        features = self.backbone(inputs, training=training)
        neck_out = self.neck(features, training=training)
        raw_output = self.head(neck_out, training=training)
        
        return {'raw_output': raw_output}
