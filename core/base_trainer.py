"""
Base trainer and gradient accumulation logic.
"""
import tensorflow as tf

class BaseTrainer:
    def __init__(self, task, strategy, params):
        self.task = task
        self.strategy = strategy
        self.params = params
        self.accum_steps = params['trainer'].get('gradient_accumulation_steps', 1)
        
        # Initialize accumulation variables
        self.accum_grads = [
            tf.Variable(tf.zeros_like(v), trainable=False)
            for v in self.task.model.trainable_variables
        ]

    @tf.function
    def _accumulate_gradients(self, inputs):
        """Single step to accumulate gradients."""
        def step_fn(inputs):
            images = inputs['image']
            labels = inputs
            
            with tf.GradientTape() as tape:
                outputs = self.task.model(images, training=True)
                unscaled_loss = tf.cast(self.task.loss_fn(labels, outputs), tf.float32)
                # Scale by NBS and accumulation steps
                loss = unscaled_loss / tf.cast(self.task.nbs * self.accum_steps, tf.float32)
                
                if self.task.use_loss_scale:
                    loss = self.task.optimizer.get_scaled_loss(loss)
                    
            grads = tape.gradient(loss, self.task.model.trainable_variables)
            
            if self.task.use_loss_scale:
                grads = self.task.optimizer.get_unscaled_gradients(grads)
            return grads, unscaled_loss

        per_replica_grads, per_replica_loss = self.strategy.run(step_fn, args=(inputs,))
        
        # Reduce gradients across replicas
        grads = [self.strategy.reduce(tf.distribute.ReduceOp.SUM, g, axis=None) for g in per_replica_grads]
        
        # Add to accumulation variables
        for i in range(len(self.accum_grads)):
            self.accum_grads[i].assign_add(grads[i])
            
        return self.strategy.reduce(tf.distribute.ReduceOp.SUM, per_replica_loss, axis=None)

    @tf.function
    def _apply_accumulated_gradients(self):
        """Apply accumulated gradients to the optimizer."""
        def apply_fn():
            grads = [g.read_value() for g in self.accum_grads]
            
            # Apply gradient clipping
            clip_norm = self.params['trainer'].get('gradient_clip_norm', 0.0)
            if clip_norm > 0.0:
                grads, _ = tf.clip_by_global_norm(grads, clip_norm)
                
            self.task.optimizer.apply_gradients(zip(grads, self.task.model.trainable_variables))
            
            # Reset accumulation variables
            for g in self.accum_grads:
                g.assign(tf.zeros_like(g))

        self.strategy.run(apply_fn)

    def train_loop(self, dataset, epochs):
        iterator = iter(dataset)
        steps_per_epoch = self.params['dataset']['num_train_examples'] // (
            self.params['trainer']['batch_size']['per_replica_batch_size'] * self.strategy.num_replicas_in_sync
        )
        
        for epoch in range(epochs):
            total_loss = 0.0
            for step in range(steps_per_epoch // self.accum_steps):
                # Accumulation inner loop
                step_loss = 0.0
                for _ in range(self.accum_steps):
                    inputs = next(iterator)
                    step_loss += self._accumulate_gradients(inputs)
                
                # Apply accumulated gradients
                self._apply_accumulated_gradients()
                
                total_loss += step_loss / float(self.accum_steps)
                
                if step % self.params['logging']['log_every_n_steps'] == 0:
                    print(f"Epoch {epoch} Step {step}: Loss {step_loss.numpy() / self.accum_steps}")
            
            print(f"Epoch {epoch} completed. Avg Loss: {total_loss.numpy() / (steps_per_epoch // self.accum_steps)}")
