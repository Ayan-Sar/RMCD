"""
RMCD Utilities Module

Contains utility functions for preprocessing, postprocessing, metrics,
threshold computation, visualization, and configuration management.
"""

from rmcd.utils.preprocessing import normalize_image, coregister_images
from rmcd.utils.postprocessing import morphological_cleanup, filter_small_components
from rmcd.utils.metrics import compute_all_metrics, compute_f1_score, compute_iou
from rmcd.utils.threshold import otsu_threshold, percentile_threshold, statistical_threshold
from rmcd.utils.config import load_config

__all__ = [
    'normalize_image',
    'coregister_images',
    'morphological_cleanup',
    'filter_small_components',
    'compute_all_metrics',
    'compute_f1_score',
    'compute_iou',
    'otsu_threshold',
    'percentile_threshold',
    'statistical_threshold',
    'load_config',
]
