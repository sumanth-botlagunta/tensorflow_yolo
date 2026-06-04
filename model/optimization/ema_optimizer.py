"""Exponential Moving Average."""
import tensorflow as tf

class EMAOptimizer(tf.keras.optimizers.Optimizer):
    def __init__(self, optimizer, ema_decay=0.9999, **kwargs):
        super().__init__(name="EMAOptimizer", **kwargs)
        self.optimizer = optimizer
        self.ema_decay = ema_decay
