"""
Threshold Selection Module

Implements various threshold selection methods for converting continuous
distance maps to binary change maps.

Methods:
    - Otsu's method: Maximizes inter-class variance (automatic)
    - Percentile: Fixed percentile of distance distribution
    - Statistical: Mean + k*std hypothesis testing
"""

import numpy as np
from typing import Optional, Union


def otsu_threshold(distance_map: np.ndarray) -> float:
    """
    Compute optimal threshold using Otsu's method.
    
    Finds the threshold that maximizes the inter-class variance between
    change and no-change regions. Fully automatic, no parameters needed.
    
    Args:
        distance_map: Distance values (H, W) or flattened (N,)
    
    Returns:
        Optimal threshold value
    
    Reference:
        Otsu, N. (1979). "A threshold selection method from gray-level
        histograms." IEEE TSMC, 9(1), 62-66.
    """
    # Flatten if necessary
    values = distance_map.ravel()
    
    # Remove NaN/Inf
    values = values[np.isfinite(values)]
    
    if len(values) == 0:
        return 0.0
    
    # Compute histogram
    n_bins = min(256, len(np.unique(values)))
    hist, bin_edges = np.histogram(values, bins=n_bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    
    # Normalize histogram
    hist = hist.astype(float)
    hist = hist / hist.sum()
    
    # Compute cumulative sums
    cum_sum = np.cumsum(hist)
    cum_mean = np.cumsum(hist * bin_centers)
    
    # Global mean
    global_mean = cum_mean[-1]
    
    # Between-class variance
    # Avoid division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        between_var = (global_mean * cum_sum - cum_mean) ** 2 / (cum_sum * (1 - cum_sum))
    
    # Handle NaN/Inf
    between_var = np.nan_to_num(between_var, nan=0, posinf=0, neginf=0)
    
    # Find threshold with maximum between-class variance
    max_idx = np.argmax(between_var)
    threshold = bin_centers[max_idx]
    
    return float(threshold)


def percentile_threshold(
    distance_map: np.ndarray,
    percentile: float = 95
) -> float:
    """
    Compute threshold at given percentile of distance distribution.
    
    Simple method assuming that a fixed fraction of pixels are changes.
    
    Args:
        distance_map: Distance values (H, W) or flattened (N,)
        percentile: Percentile value [0, 100]. Default 95 means
                   top 5% of distances are classified as change.
    
    Returns:
        Threshold value at given percentile
    """
    values = distance_map.ravel()
    values = values[np.isfinite(values)]
    
    if len(values) == 0:
        return 0.0
    
    return float(np.percentile(values, percentile))


def statistical_threshold(
    distance_map: np.ndarray,
    alpha: float = 0.05,
    assume_normal: bool = True
) -> float:
    """
    Compute threshold using statistical hypothesis testing.
    
    Models the no-change distribution as Gaussian and sets threshold
    at significance level alpha.
    
    Args:
        distance_map: Distance values (H, W) or flattened (N,)
        alpha: Significance level (default 0.05 = 95% confidence)
        assume_normal: If True, use normal distribution. If False, use
                      empirical percentile.
    
    Returns:
        Threshold value for given significance level
    
    Mathematical formulation:
        threshold = μ + z_{1-α} * σ
        
        where z_{1-α} is the (1-α) quantile of standard normal
    """
    from scipy import stats
    
    values = distance_map.ravel()
    values = values[np.isfinite(values)]
    
    if len(values) == 0:
        return 0.0
    
    mu = np.mean(values)
    sigma = np.std(values)
    
    if assume_normal:
        # z-score for given confidence level
        z = stats.norm.ppf(1 - alpha)
        threshold = mu + z * sigma
    else:
        # Empirical percentile
        threshold = np.percentile(values, (1 - alpha) * 100)
    
    return float(threshold)


def adaptive_threshold(
    distance_map: np.ndarray,
    block_size: int = 11,
    c: float = 2.0
) -> np.ndarray:
    """
    Compute local adaptive threshold for each pixel.
    
    Uses local mean in neighborhood around each pixel. Useful when
    change intensity varies spatially.
    
    Args:
        distance_map: Distance values (H, W)
        block_size: Size of local neighborhood (must be odd)
        c: Constant subtracted from local mean
    
    Returns:
        Binary map after local thresholding (H, W)
    """
    from scipy.ndimage import uniform_filter
    
    if distance_map.ndim != 2:
        distance_map = distance_map.reshape(int(np.sqrt(len(distance_map))), -1)
    
    # Compute local mean
    local_mean = uniform_filter(distance_map.astype(float), size=block_size, mode='reflect')
    
    # Threshold: change if distance > local_mean - c
    # (subtracting c makes it more conservative)
    threshold_map = local_mean - c
    
    return (distance_map > threshold_map).astype(np.uint8)


def multi_threshold(
    distance_map: np.ndarray,
    methods: list = ['otsu', 'percentile', 'statistical'],
    aggregation: str = 'majority'
) -> np.ndarray:
    """
    Apply multiple threshold methods and aggregate.
    
    Combines multiple thresholding methods for more robust detection.
    
    Args:
        distance_map: Distance values (H, W)
        methods: List of methods to apply
        aggregation: How to combine results:
                    'majority' = pixel is change if majority of methods agree
                    'any' = pixel is change if any method detects it
                    'all' = pixel is change only if all methods agree
    
    Returns:
        Binary change map (H, W)
    """
    results = []
    
    for method in methods:
        if method == 'otsu':
            thresh = otsu_threshold(distance_map)
        elif method == 'percentile':
            thresh = percentile_threshold(distance_map, 95)
        elif method == 'statistical':
            thresh = statistical_threshold(distance_map, 0.05)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        results.append((distance_map > thresh).astype(int))
    
    # Stack results
    stacked = np.stack(results, axis=-1)
    
    # Aggregate
    if aggregation == 'majority':
        # More than half must agree
        votes = np.sum(stacked, axis=-1)
        return (votes > len(methods) / 2).astype(np.uint8)
    elif aggregation == 'any':
        return (np.max(stacked, axis=-1) > 0).astype(np.uint8)
    elif aggregation == 'all':
        return (np.min(stacked, axis=-1) > 0).astype(np.uint8)
    else:
        raise ValueError(f"Unknown aggregation: {aggregation}")


def find_optimal_threshold(
    distance_map: np.ndarray,
    ground_truth: np.ndarray,
    metric: str = 'f1',
    n_thresholds: int = 100
) -> tuple:
    """
    Find threshold that maximizes given metric (requires ground truth).
    
    Useful for validation and parameter tuning. Not used in actual
    inference since ground truth is unavailable.
    
    Args:
        distance_map: Distance values (H, W)
        ground_truth: Binary ground truth (H, W)
        metric: Metric to optimize ('f1', 'iou', 'accuracy')
        n_thresholds: Number of thresholds to try
    
    Returns:
        Tuple of (optimal_threshold, best_metric_value)
    """
    from rmcd.utils.metrics import compute_f1_score, compute_iou
    
    values = distance_map.ravel()
    gt = ground_truth.ravel().astype(bool)
    
    # Generate candidate thresholds
    thresholds = np.linspace(np.min(values), np.max(values), n_thresholds)
    
    best_thresh = 0
    best_score = 0
    
    for thresh in thresholds:
        pred = values > thresh
        
        if metric == 'f1':
            score = compute_f1_score(pred, gt)
        elif metric == 'iou':
            score = compute_iou(pred, gt)
        elif metric == 'accuracy':
            score = np.mean(pred == gt)
        else:
            raise ValueError(f"Unknown metric: {metric}")
        
        if score > best_score:
            best_score = score
            best_thresh = thresh
    
    return float(best_thresh), float(best_score)
