# TF2-VISION-YOLO (YOLOv8 on H100)

Production-grade TensorFlow 2 YOLOv8 object detection training system optimized for H100 clusters.

## Features
- **NVIDIA H100 Optimized:** `mixed_bfloat16`, XLA compilation, MultiWorkerMirroredStrategy with NCCL.
- **YOLOv8 Architecture:** Faithfully reproduces CSPDarkNet, PANet, and Decoupled Head.
- **Data Pipeline:** Prefetching, AutoShard, TFRecords, Graph-compiled Mosaic.
- **MLflow & PostgreSQL:** Enterprise experiment tracking.
- **Dockerized:** Fully reproducible Ubuntu + CUDA 12.3 + TF 2.15 environment.

## Setup

1. **Build Docker container:**
   ```bash
   docker compose build
   ```

2. **Initialize Database:**
   ```bash
   INIT_MLFLOW_DB=true docker compose up postgres trainer
   ```

## Training

Run via docker-compose:
```bash
docker compose up trainer
```

Or manually using the training script:
```bash
python train.py --config_file configs/params.yaml --params_override="runtime.num_gpus=2"
```

## Exporting

Export a trained checkpoint to a SavedModel:
```bash
python export_model.py --checkpoint_path /runs/yolov8_experiment/best_checkpoint --output_path /runs/yolov8_experiment/saved_model
```

## Utilities
- `scripts/convert_to_tfrecord.py`
- `scripts/profile_pipeline.py`
- `scripts/benchmark_gpu.py`
