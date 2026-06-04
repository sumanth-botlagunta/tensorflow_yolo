"""
Benchmark training throughput.
"""
import time
import argparse
import tensorflow as tf
import yaml
from core.train_utils import get_distribution_strategy
from model.yolo_model import YOLOv8Model
from losses.yolo_loss import TaskAlignedLossExtended
from task.yolo import YOLOv8Task

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_file', type=str, default='configs/params.yaml')
    parser.add_argument('--num_steps', type=int, default=50)
    args = parser.parse_args()

    with open(args.config_file, 'r') as f:
        params = yaml.safe_load(f)
        
    strategy = get_distribution_strategy(params)
    img_size = params['model']['input_size'][0]
    batch_size = params['trainer']['batch_size']['per_replica_batch_size'] * strategy.num_replicas_in_sync

    with strategy.scope():
        model = YOLOv8Model(params)
        optimizer = tf.keras.optimizers.Adam(0.001)
        loss_fn = TaskAlignedLossExtended(params)
        task = YOLOv8Task(params, model, optimizer, loss_fn, batch_size)
        
        # Build model
        model(tf.zeros([1, img_size, img_size, 3]))

    print(f"Benchmarking training for {args.num_steps} steps...")
    
    # Dummy inputs
    inputs = {
        'image': tf.random.uniform([batch_size, img_size, img_size, 3]),
        'groundtruth_boxes': tf.random.uniform([batch_size, 10, 4]),
        'groundtruth_classes': tf.random.uniform([batch_size, 10], maxval=80, dtype=tf.int32),
        'groundtruth_polygons': tf.random.uniform([batch_size, 10, 108]),
        'groundtruth_dists': tf.random.uniform([batch_size, 10, 1])
    }

    # Warmup
    print("Warmup...")
    strategy.run(task.train_step, args=(inputs,))
    
    start_time = time.time()
    for i in range(args.num_steps):
        strategy.run(task.train_step, args=(inputs,))
        if i % 10 == 0:
            print(f"Step {i}...")
            
    duration = time.time() - start_time
    avg_step_time = (duration / args.num_steps) * 1000
    images_per_sec = (batch_size * args.num_steps) / duration
    
    print("\n--- GPU Benchmark Results ---")
    print(f"Throughput: {images_per_sec:.2f} images/sec")
    print(f"Average step_time: {avg_step_time:.2f} ms")

if __name__ == '__main__':
    main()
