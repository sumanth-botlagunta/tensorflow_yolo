"""Registry system."""
class Registry:
    def __init__(self, name):
        self._name = name
        self._registry = {}
        
    def register(self, name):
        def decorator(cls):
            self._registry[name] = cls
            return cls
        return decorator
        
    def get(self, name):
        return self._registry.get(name)

TASK_REGISTRY = Registry("Task")
MODEL_REGISTRY = Registry("Model")
