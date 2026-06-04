"""
TFDS feature decoders.
"""
import tensorflow as tf

def decode_tfds_detection(features):
    """
    Maps TFDS detection features to the contract in Section 6.4.
    """
    # Example for COCO-like TFDS structure
    return {
        'image': features['image'],
        'groundtruth_classes': features['objects']['label'],
        'groundtruth_boxes': features['objects']['bbox'],
        'source_id': tf.cast(features['image/id'], tf.string) if 'image/id' in features else tf.constant(""),
    }
