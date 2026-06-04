"""
Production training entrypoint for TF2 YOLOv8.
"""
from absl import app
from absl import flags
from absl import logging
import tensorflow as tf
import yaml
import os

from core.train_utils import get_distribution_strategy
from model.yolo_model import YOLOv8Model
from losses.yolo_loss import TaskAlignedLossExtended
from task.yolo import YOLOv8Task
from core.input_reader import build_dataset
from core.base_trainer import BaseTrainer
from orbit.controller import Controller
from mlflow.mlflow_callback import MLflowCallback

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

def main(argv):
    params = load_params(FLAGS.config_file, FLAGS.params_override)
    
    # 1. Setup Distribution Strategy
    strategy = get_distribution_strategy(params)
    
    with strategy.scope():
        # 2. Build Model
        model = YOLOv8Model(params)
        
        # 3. Build Optimizer with Warmup and Cosine Decay
        initial_lr = params['trainer']['learning_rate']['cosine']['initial_learning_rate']
        optimizer = tf.keras.optimizers.Adam(learning_rate=initial_lr)
        
        # 4. Build Loss
        loss_fn = TaskAlignedLossExtended(params)
        
        # 5. Build Task
        global_batch_size = params['trainer']['batch_size']['per_replica_batch_size'] * strategy.num_replicas_in_sync
        task = YOLOv8Task(params, model, optimizer, loss_fn, global_batch_size)
        
        # Build model weights by calling on dummy input
        img_size = params['model']['input_size'][0]
        model(tf.zeros([1, img_size, img_size, 3]))
        
        # 6. Build Datasets
        train_dataset = build_dataset(params, is_training=True, num_gpus=strategy.num_replicas_in_sync)
        val_dataset = build_dataset(params, is_training=False, num_gpus=strategy.num_replicas_in_sync)
        
        # 7. Build Trainer
        trainer = BaseTrainer(task, strategy, params)
        
        # 8. Setup Callbacks (MLflow, etc.)
        mlflow_cb = MLflowCallback(params)
        mlflow_cb.on_train_begin()
        
        # 9. Orbit Controller
        controller = Controller(strategy, trainer)
        
        # 10. Training Loop
        logging.info("Starting training loop...")
        trainer.train_loop(train_dataset, epochs=params['trainer']['train_epochs'])
        
        mlflow_cb.on_train_end()
        logging.info("Training complete.")

if __name__ == '__main__':
    app.run(main)
