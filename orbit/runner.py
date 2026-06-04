"""
Orbit Runner.
"""
import tensorflow as tf

class Runner:
    """
    Standard Orbit Runner for training and evaluation.
    """
    def __init__(self, task, strategy):
        self.task = task
        self.strategy = strategy

    def train_step(self, iterator):
        """Runs a single training step."""
        def step_fn(inputs):
            return self.task.train_step(inputs)

        return self.strategy.run(step_fn, args=(next(iterator),))

    def eval_step(self, iterator):
        """Runs a single evaluation step."""
        def step_fn(inputs):
            return self.task.eval_step(inputs)

        return self.strategy.run(step_fn, args=(next(iterator),))
