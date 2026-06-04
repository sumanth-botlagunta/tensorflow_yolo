"""Backbone registry configurations."""
import dataclasses

@dataclasses.dataclass
class BackboneConfig:
    """Base backbone config."""
    name: str = "CSPDarkNet_yolov8"
    depth_multiplier: float = 1.0
    width_multiplier: float = 1.0
