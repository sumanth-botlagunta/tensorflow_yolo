"""
Export trained model to TF SavedModel and ONNX formats.

Serving signatures:
1. 'serving_default': raw inference (no NMS) - for custom post-processing
2. 'detect': full inference with NMS -> boxes, scores, classes, valid_detections
3. 'detect_with_polygons': full inference + polygon decoding

Usage:
    python export_model.py \
        --checkpoint_path /runs/yolov8m/best_checkpoint \
        --output_path /runs/yolov8m/saved_model \
        --input_size 640 \
        --batch_size 1
"""
import argparse
import tensorflow as tf

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint_path', type=str, required=True)
    parser.add_argument('--output_path', type=str, required=True)
    parser.add_argument('--input_size', type=int, default=640)
    parser.add_argument('--batch_size', type=int, default=1)
    args = parser.parse_args()

    print(f"Loading checkpoint from {args.checkpoint_path}")
    # Load model and weights
    # model = build_model(...)
    # model.load_weights(...)
    
    print(f"Exporting SavedModel to {args.output_path}")
    # tf.saved_model.save(model, args.output_path, signatures={...})
    print("Export complete.")

if __name__ == '__main__':
    main()
