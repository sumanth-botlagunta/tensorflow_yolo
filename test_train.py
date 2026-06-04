"""
Main training script updated for dummy data test.
"""
from absl import app
from absl import flags
import tensorflow as tf
import yaml
import numpy as np
from core.train_utils import get_distribution_strategy
from model.yolo_model import YOLOv8Model
from losses.yolo_loss import TaskAlignedLossExtended
from core.base_trainer import BaseTrainer
from task.yolo import YOLOv8Task

FLAGS = flags.FLAGS

flags.DEFINE_string('config_file', 'configs/params.yaml', 'Path to training configuration file.')
flags.DEFINE_string('params_override', '', 'Comma-separated list of param overrides.')
flags.DEFINE_string('mode', 'train_and_eval', 'Mode: train, eval, or train_and_eval')
flags.DEFINE_boolean('resume', False, 'Resume training from checkpoint')

def load_params(config_file, overrides):
    with open(config_file, 'r') as f:
        params = yaml.safe_load(f)
    
    if overrides:
        for override in overrides.split(','):
            if '=' not in override: continue
            key, val = override.split('=')
            keys = key.split('.')
            d = params
            for k in keys[:-1]:
                d = d.setdefault(k, {})
            # Basic type inference
            if val.lower() == 'true': val = True
            elif val.lower() == 'false': val = False
            elif val.isdigit(): val = int(val)
            else:
                try: val = float(val)
                except ValueError: pass
            d[keys[-1]] = val
    return params

def get_dummy_dataset(params, num_gpus):
    batch_size = params['trainer']['batch_size']['per_replica_batch_size'] * num_gpus
    img_size = params['model']['input_size'][0]
    
    def generator():
        while True:
            yield {
                'image': np.random.rand(img_size, img_size, 3).astype(np.float32),
                'groundtruth_boxes': np.random.rand(10, 4).astype(np.float32),
                'groundtruth_classes': np.random.randint(0, 80, size=(10,)).astype(np.int64),
                'groundtruth_polygons': np.random.rand(10, 36 * 3).astype(np.float32), # Radii, Conf, Angle
                'groundtruth_dists': np.random.rand(10, 1).astype(np.float32)
            }
            
    output_types = {
        'image': tf.float32,
        'groundtruth_boxes': tf.float32,
        'groundtruth_classes': tf.int64,
        'groundtruth_polygons': tf.float32,
        'groundtruth_dists': tf.float32
    }
    output_shapes = {
        'image': tf.TensorShape([img_size, img_size, 3]),
        'groundtruth_boxes': tf.TensorShape([10, 4]),
        'groundtruth_classes': tf.TensorShape([10]),
        'groundtruth_polygons': tf.TensorShape([10, 36 * 3]),
        'groundtruth_dists': tf.TensorShape([10, 1])
    }
    
    dataset = tf.data.Dataset.from_generator(generator, output_types=output_types, output_shapes=output_shapes)
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset

def main(argv):
    params = load_params(FLAGS.config_file, FLAGS.params_override)
    params['runtime']['mixed_precision_dtype'] = 'float32' # Local test default
    
    # 1. Setup Distribution Strategy
    strategy = get_distribution_strategy(params)
    
    with strategy.scope():
        # 2. Build model
        model = YOLOv8Model(params)
        
        # 3. Build optimizer
        optimizer = tf.keras.optimizers.Adam(0.001)
        
        # 4. Build loss
        loss_fn = TaskAlignedLossExtended(params)
        
        # 5. Build task
        global_batch_size = params['trainer']['batch_size']['per_replica_batch_size'] * strategy.num_replicas_in_sync
        task = YOLOv8Task(params, model, optimizer, loss_fn, global_batch_size)
        
        # Build model weights
        img_size = params['model']['input_size'][0]
        model(tf.zeros([1, img_size, img_size, 3]))
        
        # 6. Build trainer
        trainer = BaseTrainer(task, strategy, params)
        
        # 7. Get dummy data
        dataset = get_dummy_dataset(params, strategy.num_replicas_in_sync)
        
        print("Starting verification training test...")
        trainer.train_loop(dataset, epochs=2)
        print("Test training completed successfully.")

if __name__ == '__main__':
    app.run(main)
