"""
Orbit-style training loop controller.
"""
import tensorflow as tf
from absl import logging

class Controller:
    """
    Manages the training and evaluation loop.
    """
    def __init__(self, strategy, trainer, evaluator=None, global_step=None):
        self.strategy = strategy
        self.trainer = trainer
        self.evaluator = evaluator
        self.global_step = global_step or tf.summary.experimental.get_step()
        
    def train(self, steps):
        """Runs the training loop for a fixed number of steps."""
        logging.info("Starting training for %d steps", steps)
        
        # This is a simplified Orbit-like loop
        for _ in range(steps):
            logs = self.trainer.train_step()
            self.global_step.assign_add(1)
            
            if self.global_step % 100 == 0:
                logging.info("Step %d: Loss %f", self.global_step.numpy(), logs['total_loss'])

    def evaluate(self, steps=None):
        """Runs evaluation."""
        if not self.evaluator:
            return
            
        logging.info("Starting evaluation")
        metrics = self.evaluator.evaluate(steps)
        logging.info("Evaluation metrics: %s", metrics)
        return metrics
