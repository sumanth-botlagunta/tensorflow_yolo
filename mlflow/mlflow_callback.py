"""
Keras callback -> MLflow integration.
"""
import os
import tensorflow as tf
import mlflow

class MLflowCallback(tf.keras.callbacks.Callback):
    """
    Keras callback that logs all metrics to MLflow.
    """
    def __init__(self, params):
        super().__init__()
        self.params = params
        self.mlflow_params = params.get('mlflow', {})
        self.enabled = self.mlflow_params.get('enabled', False)
        
    def on_train_begin(self, logs=None):
        if not self.enabled:
            return
            
        mlflow.set_tracking_uri(self.mlflow_params.get('tracking_uri', ''))
        mlflow.set_experiment(self.mlflow_params.get('experiment_name', 'yolov8_training'))
        
        tags = self.mlflow_params.get('tags', {})
        self.run = mlflow.start_run(tags=tags)
        
        # Log entire params.yaml as artifact
        # mlflow.log_dict(self.params, "params.yaml")
        
        mlflow.log_param("git_commit", os.popen('git rev-parse HEAD').read().strip() if os.path.exists('.git') else "unknown")
        
    def on_epoch_end(self, epoch, logs=None):
        if not self.enabled or logs is None:
            return
            
        # Log scalar metrics
        metrics_to_log = {k: v for k, v in logs.items() if not isinstance(v, (np.ndarray, list))}
        mlflow.log_metrics(metrics_to_log, step=epoch)
        
    def on_train_end(self, logs=None):
        if not self.enabled:
            return
            
        # mlflow.log_artifact(csv_log_path)
        # mlflow.log_artifact(plot_dir)
        mlflow.end_run()
