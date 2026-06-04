"""Math ops."""
import tensorflow as tf

def safe_divide(x, y):
    return tf.math.divide_no_nan(x, y)
