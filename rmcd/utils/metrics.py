"""
Evaluation Metrics Module
"""

import numpy as np
from typing import Dict, Optional


def compute_confusion_matrix(prediction: np.ndarray, ground_truth: np.ndarray, ignore_value: Optional[int] = None) -> Dict[str, int]:
    """Compute confusion matrix components."""
    pred = prediction.ravel().astype(bool)
    gt = ground_truth.ravel().astype(bool)
    
    if ignore_value is not None:
        valid = ground_truth.ravel() != ignore_value
        pred, gt = pred[valid], gt[valid]
    
    return {'TP': int(np.sum(pred & gt)), 'TN': int(np.sum(~pred & ~gt)),
            'FP': int(np.sum(pred & ~gt)), 'FN': int(np.sum(~pred & gt))}


def compute_f1_score(prediction: np.ndarray = None, ground_truth: np.ndarray = None, confusion: Dict = None) -> float:
    """Compute F1-score."""
    if confusion is None:
        confusion = compute_confusion_matrix(prediction, ground_truth)
    tp, fp, fn = confusion['TP'], confusion['FP'], confusion['FN']
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0


def compute_iou(prediction: np.ndarray = None, ground_truth: np.ndarray = None, confusion: Dict = None) -> float:
    """Compute IoU (Jaccard index)."""
    if confusion is None:
        confusion = compute_confusion_matrix(prediction, ground_truth)
    tp, fp, fn = confusion['TP'], confusion['FP'], confusion['FN']
    return tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0


def compute_overall_accuracy(confusion: Dict) -> float:
    """Compute overall accuracy."""
    tp, tn, fp, fn = confusion['TP'], confusion['TN'], confusion['FP'], confusion['FN']
    total = tp + tn + fp + fn
    return (tp + tn) / total if total > 0 else 0.0


def compute_kappa(confusion: Dict) -> float:
    """Compute Cohen's Kappa coefficient."""
    tp, tn, fp, fn = confusion['TP'], confusion['TN'], confusion['FP'], confusion['FN']
    total = tp + tn + fp + fn
    if total == 0:
        return 0.0
    p_o = (tp + tn) / total
    p_e = ((tp + fp) / total) * ((tp + fn) / total) + ((tn + fn) / total) * ((tn + fp) / total)
    return (p_o - p_e) / (1 - p_e) if p_e < 1.0 else (1.0 if p_o == 1.0 else 0.0)


def compute_all_metrics(prediction: np.ndarray, ground_truth: np.ndarray, ignore_value: Optional[int] = None) -> Dict:
    """Compute all standard change detection metrics."""
    confusion = compute_confusion_matrix(prediction, ground_truth, ignore_value)
    tp, tn, fp, fn = confusion['TP'], confusion['TN'], confusion['FP'], confusion['FN']
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    return {
        'precision': precision, 'recall': recall,
        'f1': compute_f1_score(confusion=confusion),
        'iou': compute_iou(confusion=confusion),
        'oa': compute_overall_accuracy(confusion),
        'kappa': compute_kappa(confusion),
        'specificity': specificity,
        'balanced_accuracy': (recall + specificity) / 2,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn
    }


def print_metrics(metrics: Dict, name: str = 'Results'):
    """Pretty-print metrics dictionary."""
    print(f"\n{'='*50}\n {name}\n{'='*50}")
    print(f" Precision: {metrics['precision']*100:6.2f}%  Recall: {metrics['recall']*100:6.2f}%")
    print(f" F1-Score:  {metrics['f1']*100:6.2f}%  IoU:    {metrics['iou']*100:6.2f}%")
    print(f" OA:        {metrics['oa']*100:6.2f}%  Kappa:  {metrics['kappa']:.4f}")
    print(f"{'='*50}\n")
