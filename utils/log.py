"""
Structured logger + TensorBoard writer.
"""
import tensorflow as tf

SCALAR_METRICS = [
    'loss/total', 'loss/box', 'loss/cls', 'loss/dfl',
    'loss/dist', 'loss/poly', 'loss/poly_conf', 'loss/poly_angle',
    'metrics/AP', 'metrics/AP50', 'metrics/AP75',
    'metrics/APsmall', 'metrics/APmedium', 'metrics/APlarge',
    'metrics/AR1', 'metrics/AR10', 'metrics/AR100',
    'optimizer/learning_rate', 'optimizer/momentum',
    'optimizer/gradient_norm', 'optimizer/ema_decay',
    'hardware/gpu_utilization_pct', 'hardware/gpu_memory_used_gb',
    'hardware/steps_per_second', 'hardware/images_per_second',
    'hardware/data_pipeline_wait_ms',
]

HISTOGRAM_METRICS = [
    'backbone/stem_weights', 'backbone/c2f_weights',
    'neck/upsample_weights', 'head/box_weights', 'head/cls_weights',
    'gradients/backbone_grad_norm', 'gradients/head_grad_norm',
]

IMAGE_SUMMARIES = [
    'val/predictions',
    'val/gt',
]

class TensorBoardLogger:
    def __init__(self, log_dir):
        self.writer = tf.summary.create_file_writer(log_dir)

    def log_scalars(self, metrics_dict, step):
        with self.writer.as_default():
            for name, value in metrics_dict.items():
                if name in SCALAR_METRICS:
                    tf.summary.scalar(name, value, step=step)

    def log_images(self, name, images, step):
        with self.writer.as_default():
            tf.summary.image(name, images, step=step, max_outputs=4)
