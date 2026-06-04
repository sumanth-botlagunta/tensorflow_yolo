"""
Experiment factory for generating configurations.
"""
import yaml
import os

def get_exp_config(experiment_type):
    """
    Loads experiment-specific YAML overrides.
    """
    # Assuming experiment_type corresponds to a filename in configs/experiments/yolo/
    config_path = f"configs/experiments/yolo/{experiment_type}.yaml"
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}
