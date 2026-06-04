"""Abstract task."""
import abc
import tensorflow as tf

class BaseTask(abc.ABC):
    """Base Task for Orbit Controller."""
    @abc.abstractmethod
    def train_step(self, inputs):
        """Train step."""
        raise NotImplementedError("Must be implemented in subclass.")
    
    @abc.abstractmethod
    def eval_step(self, inputs):
        """Eval step."""
        raise NotImplementedError("Must be implemented in subclass.")
