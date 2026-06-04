"""build_yolov8() factory."""
from model.yolo_model import YOLOv8Model

def build_yolov8(params):
    return YOLOv8Model(params)
