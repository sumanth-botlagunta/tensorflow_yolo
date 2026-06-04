"""
YOLOv8Task definition and train_step with Nominal Batch Size (NBS) scaling.
"""
import tensorflow as tf

class YOLOv8Task:
    def __init__(self, params, model, optimizer, loss_fn, global_batch_size):
        self.params = params
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.global_batch_size = global_batch_size
        
        # Nominal Batch Size for loss normalization
        self.nbs = params['losses'].get('nbs', 64)
        # Scaling factor: Adjust loss based on how far we are from nominal batch size
        self.accum_factor = max(1, round(self.nbs / global_batch_size))
        
        # Determine if we need LossScaleOptimizer
        policy = tf.keras.mixed_precision.global_policy()
        self.use_loss_scale = policy.name == 'mixed_float16'
        
        if self.use_loss_scale and not isinstance(optimizer, tf.keras.mixed_precision.LossScaleOptimizer):
            self.optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer)

    @tf.function(jit_compile=False)  # Set to True for H100 GPU clusters
    def train_step(self, inputs):
        """
        Single distributed training step with NBS normalization.
        """
        images = inputs['image']
        labels = inputs
        
        with tf.GradientTape() as tape:
            outputs = self.model(images, training=True)
            
            # 1. Compute Raw Loss
            unscaled_loss = tf.cast(self.loss_fn(labels, outputs), tf.float32)
            
            # 2. Apply Nominal Batch Size (NBS) Scaling
            # Gradient magnitude is normalized against a nominal batch size of 64
            # as per Ultralytics YOLOv8 standards.
            loss = unscaled_loss / tf.cast(self.nbs, tf.float32)
            
            if self.use_loss_scale:
                loss = self.optimizer.get_scaled_loss(loss)
                
        # Compute gradients
        gradients = tape.gradient(loss, self.model.trainable_variables)
        
        if self.use_loss_scale:
            gradients = self.optimizer.get_unscaled_gradients(gradients)
            
        # Apply gradient clipping
        clip_norm = self.params['trainer'].get('gradient_clip_norm', 0.0)
        if clip_norm > 0.0:
            gradients, _ = tf.clip_by_global_norm(gradients, clip_norm)
            
        # Apply gradients
        self.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
        
        return unscaled_loss
