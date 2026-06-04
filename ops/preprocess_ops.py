"""
Preprocessing operations for YOLOv8.
"""
import tensorflow as tf

def normalize_image(image):
    """Normalizes image to [0, 1]."""
    return tf.cast(image, tf.float32) / 255.0

def letterbox_resize(image, target_size, pad_value=114):
    """
    Resizes image with aspect ratio preservation and padding.
    """
    ih, iw = tf.shape(image)[0], tf.shape(image)[1]
    th, tw = target_size
    
    scale = tf.minimum(tf.cast(th, tf.float32) / tf.cast(ih, tf.float32),
                       tf.cast(tw, tf.float32) / tf.cast(iw, tf.float32))
    
    nh = tf.cast(tf.cast(ih, tf.float32) * scale, tf.int32)
    nw = tf.cast(tf.cast(iw, tf.float32) * scale, tf.int32)
    
    image = tf.image.resize(image, [nh, nw])
    
    # Pad to target_size
    top = (th - nh) // 2
    bottom = th - nh - top
    left = (tw - nw) // 2
    right = tw - nw - left
    
    image = tf.pad(image, [[top, bottom], [left, right], [0, 0]], constant_values=pad_value)
    
    return image, scale, [top, left]
