"""
This module contains custom metrics for semantic segmentation tasks.
"""

from tensorflow.keras import backend as K

def dice_coeff(y_true, y_pred, smooth=1.):
    """
    Dice Similarity Coefficient.

    Formula: Dice = 2 * |A ∩ B| / (|A| + |B|)

    Args:
        y_true: Ground truth masks (Tensor).
        y_pred: Predicted masks (Tensor).
        smooth (float): Smoothing factor to avoid division by zero.

    Returns:
        float: Dice coefficient score.
    """
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def dice_loss(y_true, y_pred):
    """
    Dice Loss for training.

    Formula: 1 - Dice Coefficient

    Args:
        y_true: Ground truth masks (Tensor).
        y_pred: Predicted masks (Tensor).

    Returns:
        float: Dice loss score.
    """
    return 1 - dice_coeff(y_true, y_pred)

def iou_metric(y_true, y_pred, smooth=1.):
    """
    Intersection over Union (IoU) or Jaccard Index.

    Formula: IoU = |A ∩ B| / |A ∪ B|

    Args:
        y_true: Ground truth masks (Tensor).
        y_pred: Predicted masks (Tensor).
        smooth (float): Smoothing factor to avoid division by zero.

    Returns:
        float: IoU score.
    """
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    
    intersection = K.sum(K.abs(y_true_f * y_pred_f))
    union = K.sum(y_true_f) + K.sum(y_pred_f) - intersection
    
    iou = (intersection + smooth) / (union + smooth)
    
    return iou
