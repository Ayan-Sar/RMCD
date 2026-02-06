"""
Visualization Module

Provides visualization utilities for change detection results.
"""

import numpy as np
from typing import Optional, Tuple, List
import warnings


def create_change_overlay(
    image: np.ndarray,
    change_map: np.ndarray,
    color: Tuple[int, int, int] = (255, 0, 0),
    alpha: float = 0.5
) -> np.ndarray:
    """
    Create overlay of change map on original image.
    
    Args:
        image: Original image (H, W, 3) or (H, W)
        change_map: Binary change map (H, W)
        color: RGB color for change regions
        alpha: Transparency (0=invisible, 1=opaque)
    
    Returns:
        Overlay image (H, W, 3) with changes highlighted
    """
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    
    image = image.astype(float)
    if image.max() > 1:
        image = image / 255.0
    
    overlay = image.copy()
    mask = change_map.astype(bool)
    
    for c in range(3):
        overlay[:, :, c][mask] = (1 - alpha) * image[:, :, c][mask] + alpha * (color[c] / 255.0)
    
    return (overlay * 255).astype(np.uint8)


def create_comparison_figure(
    image1: np.ndarray,
    image2: np.ndarray,
    prediction: np.ndarray,
    ground_truth: Optional[np.ndarray] = None,
    save_path: Optional[str] = None
) -> None:
    """
    Create side-by-side comparison figure.
    
    Args:
        image1: First temporal image
        image2: Second temporal image
        prediction: Predicted change map
        ground_truth: Optional ground truth
        save_path: Path to save figure (shows if None)
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        warnings.warn("matplotlib not available")
        return
    
    n_cols = 4 if ground_truth is not None else 3
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))
    
    axes[0].imshow(image1 if image1.ndim == 3 else image1, cmap='gray')
    axes[0].set_title('Time 1')
    axes[0].axis('off')
    
    axes[1].imshow(image2 if image2.ndim == 3 else image2, cmap='gray')
    axes[1].set_title('Time 2')
    axes[1].axis('off')
    
    axes[2].imshow(prediction, cmap='gray')
    axes[2].set_title('Prediction')
    axes[2].axis('off')
    
    if ground_truth is not None:
        axes[3].imshow(ground_truth, cmap='gray')
        axes[3].set_title('Ground Truth')
        axes[3].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_distance_histogram(
    distance_map: np.ndarray,
    threshold: Optional[float] = None,
    save_path: Optional[str] = None
) -> None:
    """
    Plot histogram of distance values with optional threshold line.
    
    Args:
        distance_map: Distance values (H, W) or flattened
        threshold: Optional threshold to mark
        save_path: Path to save figure
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        warnings.warn("matplotlib not available")
        return
    
    values = distance_map.ravel()
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(values, bins=100, density=True, alpha=0.7, color='steelblue')
    
    if threshold is not None:
        ax.axvline(threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold: {threshold:.3f}')
        ax.legend()
    
    ax.set_xlabel('Distance')
    ax.set_ylabel('Density')
    ax.set_title('Distance Distribution')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
