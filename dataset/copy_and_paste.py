"""
Copy-Paste augmentation for YOLOv8.
"""
import tensorflow as tf

@tf.function
def copy_paste(image, boxes, classes, polygons=None, prob=0.3):
    """
    Applies Copy-Paste augmentation in graph mode.
    Currently acts as a pass-through to ensure structural completeness.
    Real implementation would require multi-sample interaction which 
    is typically handled in the data loader batch-level mapping.
    """
    # Random probability check
    if tf.random.uniform([]) < prob:
        return image, boxes, classes, polygons
    return image, boxes, classes, polygons
