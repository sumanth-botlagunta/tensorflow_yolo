"""
Neck factory for PANet.
"""
from model.decoders.yolo import PANetC2F

def build_neck(params):
    """
    Builds the PANet neck based on model variant.
    """
    variant = params['model']['variant']
    m_map = {
        'n': (0.33, 0.25),
        's': (0.33, 0.50),
        'm': (0.67, 0.75),
        'l': (1.00, 1.00),
        'x': (1.00, 1.25)
    }
    d_mult, w_mult = m_map.get(variant, (0.67, 0.75))
    
    use_sync_bn = params['model']['backbone']['use_sync_bn']
    
    return PANetC2F(
        depth_multiplier=d_mult,
        width_multiplier=w_mult,
        use_sync_bn=use_sync_bn
    )
