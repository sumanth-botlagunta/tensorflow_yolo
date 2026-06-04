#!/bin/bash
set -e

# Validate GPU availability
python -c "import tensorflow as tf; print(f'GPUs: {tf.config.list_physical_devices(\"GPU\")}')"

# Initialize MLflow DB if needed
if [ "${INIT_MLFLOW_DB:-false}" = "true" ]; then
    mlflow db upgrade "${MLFLOW_TRACKING_URI}"
fi

exec "$@"
