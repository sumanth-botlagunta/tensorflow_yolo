"""Optimizer factory."""
import tensorflow as tf
from model.optimization.sgd_torch import SGDTorch

def build_optimizer(params, learning_rate):
    opt_type = params['trainer']['optimizer']['type']
    if opt_type == 'sgd_torch':
        return SGDTorch(learning_rate=learning_rate)
    return tf.keras.optimizers.Adam(learning_rate)
