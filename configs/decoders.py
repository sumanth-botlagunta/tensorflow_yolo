"""Decoder registry configurations."""
import dataclasses

@dataclasses.dataclass
class DecoderConfig:
    """Base decoder config."""
    name: str = "PANet_C2F"
