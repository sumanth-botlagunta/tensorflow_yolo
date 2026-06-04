"""
COCO evaluation utilities.
"""
from evaluation.coco_evaluator import COCOEvaluator

def get_coco_metrics(annotation_file, predictions):
    """
    Computes COCO metrics for a set of predictions.
    predictions: list of (image_id, boxes, scores, classes)
    """
    evaluator = COCOEvaluator(annotation_file)
    for img_id, boxes, scores, classes in predictions:
        evaluator.add_predictions(img_id, boxes, scores, classes)
    return evaluator.evaluate()
