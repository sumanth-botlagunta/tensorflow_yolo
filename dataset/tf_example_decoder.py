"""
TFRecord decoder for YOLOv8 features.
"""
import tensorflow as tf
from dataset.decoder import Decoder

class TFExampleDecoder(Decoder):
    """Decodes standard TFRecords into YOLOv8 feature dicts."""
    def __init__(self, include_polygon=True, include_distance=True):
        self.include_polygon = include_polygon
        self.include_distance = include_distance

    def decode(self, record):
        """Parse TFRecord example."""
        keys_to_features = {
            'source_id': tf.io.FixedLenFeature([], tf.string),
            'image': tf.io.FixedLenFeature([], tf.string),
            'height': tf.io.FixedLenFeature([], tf.int64),
            'width': tf.io.FixedLenFeature([], tf.int64),
            'groundtruth_classes': tf.io.VarLenFeature(tf.int64),
            'groundtruth_boxes': tf.io.VarLenFeature(tf.float32),
            'groundtruth_is_crowd': tf.io.VarLenFeature(tf.int64),
            'groundtruth_area': tf.io.VarLenFeature(tf.float32),
        }
        
        if self.include_polygon:
            keys_to_features['groundtruth_polygons'] = tf.io.VarLenFeature(tf.float32)
        if self.include_distance:
            keys_to_features['groundtruth_dists'] = tf.io.VarLenFeature(tf.float32)

        parsed = tf.io.parse_single_example(record, keys_to_features)
        
        # Decode image bytes
        image = tf.image.decode_jpeg(parsed['image'], channels=3)
        
        # Sparse to dense conversion
        boxes = tf.reshape(tf.sparse.to_dense(parsed['groundtruth_boxes']), [-1, 4])
        classes = tf.sparse.to_dense(parsed['groundtruth_classes'])
        is_crowd = tf.sparse.to_dense(parsed['groundtruth_is_crowd'])
        area = tf.sparse.to_dense(parsed['groundtruth_area'])
        
        decoded = {
            'source_id': parsed['source_id'],
            'image': image,
            'height': parsed['height'],
            'width': parsed['width'],
            'groundtruth_classes': classes,
            'groundtruth_boxes': boxes,
            'groundtruth_is_crowd': is_crowd,
            'groundtruth_area': area,
        }
        
        if self.include_polygon:
            decoded['groundtruth_polygons'] = tf.reshape(tf.sparse.to_dense(parsed['groundtruth_polygons']), [-1, 108])
        if self.include_distance:
            decoded['groundtruth_dists'] = tf.reshape(tf.sparse.to_dense(parsed['groundtruth_dists']), [-1, 1])

        return decoded
