"""
Fully Optimized YOLOv8 Input Pipeline with Comprehensive Augmentations.
"""
import tensorflow as tf
from ops.preprocess_ops import normalize_image
from ops.augment import (random_hsv, random_flip, mixup, bgr_swap, 
                         get_random_affine_matrix, apply_affine)
from dataset.mosaic import mosaic4

class YOLOv8InputReader:
    def __init__(self, params, is_training: bool):
        self.params = params
        self.is_training = is_training
        self.img_size = params['model']['input_size'][0]
        self.aug_params = params['dataset']['augmentation']

    def decode(self, record):
        """Parse TFRecord example matching Section 6.4 contract."""
        keys_to_features = {
            'source_id': tf.io.FixedLenFeature([], tf.string),
            'image': tf.io.FixedLenFeature([], tf.string),
            'height': tf.io.FixedLenFeature([], tf.int64),
            'width': tf.io.FixedLenFeature([], tf.int64),
            'groundtruth_classes': tf.io.VarLenFeature(tf.int64),
            'groundtruth_boxes': tf.io.VarLenFeature(tf.float32),
        }
        parsed = tf.io.parse_single_example(record, keys_to_features)
        
        # Decode image
        image = tf.image.decode_jpeg(parsed['image'], channels=3)
        image = tf.image.resize(image, [self.img_size, self.img_size])
        
        boxes = tf.reshape(tf.sparse.to_dense(parsed['groundtruth_boxes']), [-1, 4])
        classes = tf.sparse.to_dense(parsed['groundtruth_classes'])
        
        return {
            'image': tf.cast(image, tf.float32),
            'groundtruth_boxes': boxes,
            'groundtruth_classes': classes,
            'source_id': parsed['source_id']
        }

    def augment(self, data):
        """Apply sequential augmentations exactly as in Ultralytics."""
        image, boxes, classes = data['image'], data['groundtruth_boxes'], data['groundtruth_classes']
        
        if self.is_training:
            # 1. BGR/RGB Swap
            image = bgr_swap(image, prob=self.aug_params.get('bgr', 0.0))
            
            # 2. HSV Jitter
            image = random_hsv(image, 
                               h_gain=self.aug_params['hsv_h'],
                               s_gain=self.aug_params['hsv_s'],
                               v_gain=self.aug_params['hsv_v'])
            
            # 3. Random Flip
            image, boxes = random_flip(image, boxes, 
                                       px=self.aug_params['fliplr'], 
                                       py=self.aug_params['flipud'])
            
            # 4. Affine Transforms (Porting Ultralytics RandomAffine)
            matrix = get_random_affine_matrix(
                float(self.img_size),
                degrees=self.aug_params.get('degrees', 0.0),
                translate=self.aug_params.get('translate', 0.1),
                scale=self.aug_params.get('scale', 0.5),
                shear=self.aug_params.get('shear', 0.0),
                perspective=self.aug_params.get('perspective', 0.0)
            )
            image, boxes = apply_affine(image, boxes, matrix, self.img_size)
            
        # 5. Normalization
        if self.params['dataset']['preprocessing']['normalize']:
            image = image / 255.0
        
        return {
            'image': image,
            'groundtruth_boxes': boxes,
            'groundtruth_classes': classes
        }

    def build_dataset(self, num_gpus):
        """Orchestrate the high-performance pipeline."""
        params = self.params
        file_pattern = params['dataset']['train_tfrecord_pattern'] if self.is_training else params['dataset']['val_tfrecord_pattern']
        
        dataset = tf.data.Dataset.list_files(file_pattern, shuffle=self.is_training)
        
        dataset = dataset.interleave(
            lambda x: tf.data.TFRecordDataset(x, buffer_size=16 * 1024 * 1024),
            cycle_length=params['dataset']['pipeline']['interleave_cycle_length'],
            block_length=params['dataset']['pipeline']['interleave_block_length'],
            num_parallel_calls=tf.data.AUTOTUNE
        )
        
        dataset = dataset.map(self.decode, num_parallel_calls=tf.data.AUTOTUNE)
        
        if params['dataset']['preprocessing']['cache_decoded']:
            dataset = dataset.cache()
            
        if self.is_training:
            dataset = dataset.shuffle(params['dataset']['preprocessing']['shuffle_buffer_size'])
            dataset = dataset.repeat()
            
        # Batching
        global_batch_size = params['trainer']['batch_size']['per_replica_batch_size'] * num_gpus
        dataset = dataset.batch(global_batch_size, drop_remainder=True)
        
        dataset = dataset.map(self.augment, num_parallel_calls=tf.data.AUTOTUNE)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        options = tf.data.Options()
        options.experimental_distribute.auto_shard_policy = tf.data.experimental.AutoShardPolicy.DATA
        dataset = dataset.with_options(options)
        
        return dataset
