"""
YOLOv8 Box Operations (IoU, CIoU, etc.)
"""
import tensorflow as tf
import math

def bbox_iou(box1, box2, iou_type='ciou', eps=1e-7):
    """
    Computes IoU between two sets of boxes.
    box1, box2: [..., 4] in (y1, x1, y2, x2) format.
    """
    # Unpack boxes
    b1_y1, b1_x1, b1_y2, b1_x2 = tf.split(box1, 4, axis=-1)
    b2_y1, b2_x1, b2_y2, b2_x2 = tf.split(box2, 4, axis=-1)
    
    # Intersection
    inter_y1 = tf.maximum(b1_y1, b2_y1)
    inter_x1 = tf.maximum(b1_x1, b2_x1)
    inter_y2 = tf.minimum(b1_y2, b2_y2)
    inter_x2 = tf.minimum(b1_x2, b2_x2)
    
    inter_area = tf.maximum(0.0, inter_y2 - inter_y1) * tf.maximum(0.0, inter_x2 - inter_x1)
    
    # Union
    b1_area = (b1_y2 - b1_y1) * (b1_x2 - b1_x1)
    b2_area = (b2_y2 - b2_y1) * (b2_x2 - b2_x1)
    union_area = b1_area + b2_area - inter_area + eps
    
    iou = inter_area / union_area
    
    if iou_type == 'iou':
        return iou
        
    # Enclosing box
    enclose_y1 = tf.minimum(b1_y1, b2_y1)
    enclose_x1 = tf.minimum(b1_x1, b2_x1)
    enclose_y2 = tf.maximum(b1_y2, b2_y2)
    enclose_x2 = tf.maximum(b1_x2, b2_x2)
    
    enclose_w = tf.maximum(0.0, enclose_x2 - enclose_x1)
    enclose_h = tf.maximum(0.0, enclose_y2 - enclose_y1)
    
    # Diagonal distance
    c2 = enclose_w**2 + enclose_h**2 + eps
    
    # Center distance
    b1_cy = (b1_y1 + b1_y2) / 2.0
    b1_cx = (b1_x1 + b1_x2) / 2.0
    b2_cy = (b2_y1 + b2_y2) / 2.0
    b2_cx = (b2_x1 + b2_x2) / 2.0
    
    rho2 = (b1_cy - b2_cy)**2 + (b1_cx - b2_cx)**2
    
    diou = iou - rho2 / c2
    
    if iou_type == 'diou':
        return diou
        
    if iou_type == 'ciou':
        w1 = b1_x2 - b1_x1
        h1 = b1_y2 - b1_y1
        w2 = b2_x2 - b2_x1
        h2 = b2_y2 - b2_y1
        
        v = (4 / math.pi**2) * tf.pow(tf.atan(w2 / (h2 + eps)) - tf.atan(w1 / (h1 + eps)), 2)
        alpha = v / (1 - iou + v + eps)
        return diou - alpha * v
        
    return iou
