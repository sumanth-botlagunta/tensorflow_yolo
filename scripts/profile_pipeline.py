"""
Profile the tf.data pipeline to identify bottlenecks.
"""
import time
import argparse
import tensorflow as tf
import yaml
from core.input_reader import build_dataset

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_file', type=str, default='configs/params.yaml')
    parser.add_argument('--num_steps', type=int, default=100)
    args = parser.parse_args()

    with open(args.config_file, 'r') as f:
        params = yaml.safe_load(f)

    print(f"Profiling pipeline using {args.config_file} for {args.num_steps} steps...")
    
    # Use dummy patterns if data doesn't exist to allow script to run
    dataset = build_dataset(params, is_training=True, num_gpus=1)
    
    # Warmup
    iterator = iter(dataset)
    _ = next(iterator)
    
    start_time = time.time()
    for i in range(args.num_steps):
        step_start = time.time()
        _ = next(iterator)
        step_duration = (time.time() - step_start) * 1000
        if i % 10 == 0:
            print(f"Step {i}: {step_duration:.2f} ms")
            
    total_duration = time.time() - start_time
    avg_duration = (total_duration / args.num_steps) * 1000
    
    print("\n--- Pipeline Profiling Results ---")
    print(f"Steps profiled: {args.num_steps}")
    print(f"Average batch_time: {avg_duration:.2f} ms/batch")
    print(f"Throughput: {params['trainer']['batch_size']['per_replica_batch_size'] / (avg_duration/1000):.2f} images/sec")

if __name__ == '__main__':
    main()
