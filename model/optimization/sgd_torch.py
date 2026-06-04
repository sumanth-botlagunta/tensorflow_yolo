"""SGD with Torch-style momentum."""
import tensorflow as tf

class SGDTorch(tf.keras.optimizers.SGD):
    def __init__(self, learning_rate=0.01, momentum=0.937, nesterov=True, **kwargs):
        super().__init__(learning_rate=learning_rate, momentum=momentum, nesterov=nesterov, **kwargs)
