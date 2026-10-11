"""Exact, memory-efficient point-cloud metrics in released coordinates."""

import numpy as np
from scipy.spatial import cKDTree


def chamfer_distance(prediction, target):
    """PCN released-code convention: mean of the two unsquared NN means."""
    prediction, target = (np.asarray(x, dtype=np.float64) for x in (prediction, target))
    for points in (prediction, target):
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError("Chamfer requires nonempty finite [N, 3] point clouds")
    pred_to_gt = cKDTree(target).query(prediction, workers=1)[0]
    gt_to_pred = cKDTree(prediction).query(target, workers=1)[0]
    return {
        "chamfer_l1": float((pred_to_gt.mean() + gt_to_pred.mean()) / 2),
        "chamfer_l2": float(((pred_to_gt ** 2).mean() + (gt_to_pred ** 2).mean()) / 2),
        "prediction_to_target": float(pred_to_gt.mean()),
        "target_to_prediction": float(gt_to_pred.mean()),
    }
