"""Base parser."""
import abc

class Parser(abc.ABC):
    @abc.abstractmethod
    def parse(self, decoded_tensors):
        raise NotImplementedError("Must be implemented in subclass.")
