"""
YOLOv8 specific distance evaluation integration.
"""
from evaluation.distance_utils import compute_distance_error
import numpy as np

def evaluate_distance(all_pred_dists, all_gt_dists):
    """
    Aggregates distance errors across the dataset.
    """
    if not all_pred_dists:
        return {"MAE": 0.0, "RMSE": 0.0}
        
    preds = np.concatenate(all_pred_dists)
    gts = np.concatenate(all_gt_dists)
    
    return compute_distance_error(preds, gts)
