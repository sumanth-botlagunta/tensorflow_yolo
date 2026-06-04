"""Base decoder."""
import abc

class Decoder(abc.ABC):
    @abc.abstractmethod
    def decode(self, record):
        raise NotImplementedError("Must be implemented in subclass.")
