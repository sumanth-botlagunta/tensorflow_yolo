"""
Enhanced dictionary for hyperparameter management.
"""
import copy

class ParamsDict(dict):
    """
    A dictionary that allows attribute-style access and nested updates.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for key, value in self.items():
            if isinstance(value, dict):
                self[key] = ParamsDict(value)

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"'ParamsDict' object has no attribute '{key}'")

    def __setattr__(self, key, value):
        self[key] = value

    def override(self, overrides):
        """Recursively overrides values."""
        for key, value in overrides.items():
            if key in self and isinstance(self[key], ParamsDict) and isinstance(value, dict):
                self[key].override(value)
            else:
                self[key] = value

    def as_dict(self):
        """Converts back to a standard dictionary."""
        result = {}
        for key, value in self.items():
            if isinstance(value, ParamsDict):
                result[key] = value.as_dict()
            else:
                result[key] = value
        return result
