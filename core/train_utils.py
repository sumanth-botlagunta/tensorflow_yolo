"""
Distributed training helpers.
"""
import os
import tensorflow as tf

def get_distribution_strategy(params):
    """
    Returns the appropriate tf.distribute strategy.
    
    For H100 cluster with NVLink:
    - Use MirroredStrategy with NCCL cross-device ops
    - Set environment: TF_GPU_THREAD_MODE=gpu_private, TF_GPU_THREAD_COUNT=2
    """
    
    # Set environment variables for GPU threading
    os.environ['TF_GPU_THREAD_MODE'] = 'gpu_private'
    os.environ['TF_GPU_THREAD_COUNT'] = '2'
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
    
    # Enable XLA
    tf.config.optimizer.set_jit(params['runtime']['enable_xla'])
    
    # Memory growth MUST be set before any TF operation
    if params['runtime']['gpu_memory_growth']:
        gpus = tf.config.list_physical_devices('GPU')
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    
    # Mixed precision
    tf.keras.mixed_precision.set_global_policy(params['runtime']['mixed_precision_dtype'])
    
    if params['runtime']['distribution_strategy'] == 'mirrored':
        if params['runtime']['all_reduce_alg'] == 'nccl':
            cross_device_ops = tf.distribute.NcclAllReduce()
        else:
            cross_device_ops = None
            
        strategy = tf.distribute.MirroredStrategy(
            cross_device_ops=cross_device_ops
        )
    else:
        strategy = tf.distribute.get_strategy()
        
    return strategy
