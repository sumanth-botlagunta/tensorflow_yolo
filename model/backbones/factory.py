"""
Backbone factory for CSPDarkNet.
"""
from model.backbones.darknet import CSPDarkNetV8

def build_backbone(params):
    """
    Builds the appropriate backbone based on model variant.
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
    
    return CSPDarkNetV8(
        depth_multiplier=d_mult,
        width_multiplier=w_mult,
        use_sync_bn=use_sync_bn
    )
