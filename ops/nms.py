"""
NMS with attribute pass-through for YOLOv8.
"""
import tensorflow as tf

def non_max_suppression_with_attributes(
    boxes, 
    scores, 
    classes, 
    attributes=None,
    max_output_size=300, 
    iou_threshold=0.7, 
    score_threshold=0.001
):
    """
    Performs NMS and also filters associated attributes (e.g. polygons).
    boxes: [B, N, 4]
    scores: [B, N]
    classes: [B, N]
    attributes: dict of [B, N, ...] tensors
    """
    batch_size = tf.shape(boxes)[0]
    
    final_boxes = []
    final_scores = []
    final_classes = []
    final_attrs = {k: [] for k in (attributes or {})}
    final_counts = []

    for i in range(batch_size):
        # 1. Standard NMS
        # tf.image.non_max_suppression returns indices
        selected_indices = tf.image.non_max_suppression(
            boxes[i], scores[i],
            max_output_size=max_output_size,
            iou_threshold=iou_threshold,
            score_threshold=score_threshold
        )
        
        count = tf.shape(selected_indices)[0]
        
        # 2. Gather selected data
        sel_boxes = tf.gather(boxes[i], selected_indices)
        sel_scores = tf.gather(scores[i], selected_indices)
        sel_classes = tf.gather(classes[i], selected_indices)
        
        # 3. Padding to max_output_size
        paddings = [[0, max_output_size - count], [0, 0]]
        final_boxes.append(tf.pad(sel_boxes, paddings))
        final_scores.append(tf.pad(sel_scores, [[0, max_output_size - count]]))
        final_classes.append(tf.pad(sel_classes, [[0, max_output_size - count]]))
        final_counts.append(count)
        
        if attributes:
            for k, v in attributes.items():
                sel_attr = tf.gather(v[i], selected_indices)
                attr_shape = tf.shape(v)[2:]
                attr_paddings = [[0, max_output_size - count]] + [[0, 0]] * len(attr_shape)
                final_attrs[k].append(tf.pad(sel_attr, attr_paddings))

    return {
        'boxes': tf.stack(final_boxes),
        'scores': tf.stack(final_scores),
        'classes': tf.stack(final_classes),
        'num_detections': tf.stack(final_counts),
        'attributes': {k: tf.stack(v) for k, v in final_attrs.items()}
    }
