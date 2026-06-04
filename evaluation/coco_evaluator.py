"""
COCO evaluation wrapper for YOLOv8.
"""
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import json
import numpy as np
import os

class COCOEvaluator:
    """
    Evaluates detection results using COCO metrics.
    """
    def __init__(self, annotation_file):
        self.coco_gt = COCO(annotation_file)
        self.results = []

    def add_predictions(self, image_id, boxes, scores, classes):
        """
        Adds model predictions for an image.
        boxes: [N, 4] (y1, x1, y2, x2)
        scores: [N]
        classes: [N]
        """
        for i in range(len(boxes)):
            # Convert y1x1y2x2 to xywh
            y1, x1, y2, x2 = boxes[i]
            w = x2 - x1
            h = y2 - y1
            
            res = {
                "image_id": int(image_id),
                "category_id": int(classes[i]),
                "bbox": [float(x1), float(y1), float(w), float(h)],
                "score": float(scores[i])
            }
            self.results.append(res)

    def evaluate(self):
        """Runs COCO evaluation."""
        if not self.results:
            return {"AP": 0.0}
            
        # Save results to temporary file
        res_file = "tmp_results.json"
        with open(res_file, "w") as f:
            json.dump(self.results, f)
            
        coco_dt = self.coco_gt.loadRes(res_file)
        coco_eval = COCOeval(self.coco_gt, coco_dt, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        
        # Cleanup
        os.remove(res_file)
        
        return {
            "AP": coco_eval.stats[0],
            "AP50": coco_eval.stats[1],
            "AP75": coco_eval.stats[2],
        }
