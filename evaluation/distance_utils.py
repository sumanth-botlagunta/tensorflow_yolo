"""
Distance evaluation metrics logic.
"""
import numpy as np

def compute_distance_error(pred_dist, gt_dist, mask=None):
    """
    Computes mean absolute error and root mean squared error for distance.
    pred_dist: [N]
    gt_dist: [N]
    """
    if mask is not None:
        pred_dist = pred_dist[mask > 0]
        gt_dist = gt_dist[mask > 0]
        
    if len(gt_dist) == 0:
        return {"MAE": 0.0, "RMSE": 0.0}
        
    mae = np.mean(np.abs(pred_dist - gt_dist))
    rmse = np.sqrt(np.mean(np.square(pred_dist - gt_dist)))
    
    return {"MAE": mae, "RMSE": rmse}
