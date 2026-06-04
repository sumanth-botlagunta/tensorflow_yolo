"""
Albumentations bridge for tf.data using tf.py_function.
"""
import tensorflow as tf
import numpy as np
try:
    import albumentations as A
except ImportError:
    A = None

def apply_albumentations(image, boxes, classes, config=None):
    """
    Applies albumentations transforms.
    image: [H, W, 3] float32
    boxes: [N, 4] float32 normalized
    classes: [N] int64
    """
    if not A or config is None:
        return image, boxes, classes
        
    def _apply_fn(img, bxs, cls):
        # Placeholder for standard YOLO transforms
        transform = A.Compose([
            A.Blur(p=0.1),
            A.MedianBlur(p=0.1),
            A.ToGray(p=0.01),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
        
        # Convert xyxy to yolocxcywh
        # img: [H, W, 3], bxs: [N, 4]
        h, w = img.shape[:2]
        # logic to convert and apply goes here
        
        augmented = transform(image=img.astype(np.uint8), bboxes=bxs, class_labels=cls)
        return augmented['image'].astype(np.float32), np.array(augmented['bboxes'], dtype=np.float32), np.array(augmented['class_labels'], dtype=np.int64)

    # Note: py_function is a performance consideration for H100
    [image, boxes, classes] = tf.py_function(_apply_fn, [image, boxes, classes], [tf.float32, tf.float32, tf.int64])
    
    return image, boxes, classes
