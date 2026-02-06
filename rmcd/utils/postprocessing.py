"""
Post-processing Module

Implements morphological operations and connected component filtering
to clean up raw change detection maps.
"""

import numpy as np
from typing import Optional, Tuple
from scipy import ndimage


def morphological_cleanup(
    binary_map: np.ndarray,
    erosion_kernel: int = 3,
    dilation_kernel: int = 3,
    iterations: int = 1
) -> np.ndarray:
    """
    Apply morphological operations to clean binary change map.
    
    Uses erosion followed by dilation (opening) to remove small
    isolated false positives while preserving larger change regions.
    
    Args:
        binary_map: Binary change map (H, W) with values in {0, 1}
        erosion_kernel: Size of erosion structuring element
        dilation_kernel: Size of dilation structuring element
        iterations: Number of times to apply each operation
    
    Returns:
        Cleaned binary map
    """
    binary_map = binary_map.astype(np.uint8)
    
    # Create structuring elements
    erosion_struct = np.ones((erosion_kernel, erosion_kernel), dtype=np.uint8)
    dilation_struct = np.ones((dilation_kernel, dilation_kernel), dtype=np.uint8)
    
    # Apply erosion (removes small noise)
    eroded = ndimage.binary_erosion(
        binary_map, structure=erosion_struct, iterations=iterations
    ).astype(np.uint8)
    
    # Apply dilation (restores boundaries)
    dilated = ndimage.binary_dilation(
        eroded, structure=dilation_struct, iterations=iterations
    ).astype(np.uint8)
    
    return dilated


def filter_small_components(
    binary_map: np.ndarray,
    min_area: int = 50,
    connectivity: int = 8
) -> np.ndarray:
    """
    Remove connected components smaller than minimum area.
    
    Filters out small isolated detections that are likely noise,
    keeping only substantial change regions.
    
    Args:
        binary_map: Binary change map (H, W)
        min_area: Minimum area in pixels for a component to be kept
        connectivity: Pixel connectivity (4 or 8)
    
    Returns:
        Filtered binary map
    """
    binary_map = binary_map.astype(np.uint8)
    
    # Label connected components
    if connectivity == 8:
        structure = np.ones((3, 3), dtype=int)
    else:  # 4-connectivity
        structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
    
    labeled, num_features = ndimage.label(binary_map, structure=structure)
    
    if num_features == 0:
        return binary_map
    
    # Compute component sizes
    component_sizes = ndimage.sum(binary_map, labeled, range(1, num_features + 1))
    
    # Create mask for components larger than threshold
    large_components = np.zeros_like(binary_map)
    for i, size in enumerate(component_sizes):
        if size >= min_area:
            large_components[labeled == (i + 1)] = 1
    
    return large_components.astype(np.uint8)


def fill_holes(
    binary_map: np.ndarray,
    max_hole_size: Optional[int] = None
) -> np.ndarray:
    """
    Fill holes in binary change map.
    
    Fills interior holes in detected change regions.
    
    Args:
        binary_map: Binary change map (H, W)
        max_hole_size: Maximum hole size to fill (None = fill all)
    
    Returns:
        Binary map with holes filled
    """
    binary_map = binary_map.astype(np.uint8)
    
    if max_hole_size is None:
        # Fill all holes
        return ndimage.binary_fill_holes(binary_map).astype(np.uint8)
    
    # Fill only small holes
    # Invert, label background components, keep only small ones
    inverted = 1 - binary_map
    labeled, num_features = ndimage.label(inverted)
    
    # Find holes (components not touching border)
    border_labels = set()
    border_labels.update(labeled[0, :].tolist())
    border_labels.update(labeled[-1, :].tolist())
    border_labels.update(labeled[:, 0].tolist())
    border_labels.update(labeled[:, -1].tolist())
    
    filled = binary_map.copy()
    for i in range(1, num_features + 1):
        if i not in border_labels:
            # This is an interior hole
            hole_size = np.sum(labeled == i)
            if hole_size <= max_hole_size:
                filled[labeled == i] = 1
    
    return filled.astype(np.uint8)


def smooth_boundaries(
    binary_map: np.ndarray,
    sigma: float = 1.0,
    threshold: float = 0.5
) -> np.ndarray:
    """
    Smooth boundaries of change regions using Gaussian blur.
    
    Args:
        binary_map: Binary change map (H, W)
        sigma: Gaussian blur sigma
        threshold: Threshold for re-binarizing after blur
    
    Returns:
        Binary map with smoothed boundaries
    """
    from scipy.ndimage import gaussian_filter
    
    smoothed = gaussian_filter(binary_map.astype(float), sigma=sigma)
    return (smoothed > threshold).astype(np.uint8)


def remove_border_components(
    binary_map: np.ndarray,
    border_width: int = 1
) -> np.ndarray:
    """
    Remove change components touching image border.
    
    Border regions often have artifacts from padding or edge effects.
    
    Args:
        binary_map: Binary change map (H, W)
        border_width: Width of border in pixels
    
    Returns:
        Binary map with border-touching components removed
    """
    binary_map = binary_map.astype(np.uint8)
    H, W = binary_map.shape
    
    # Label components
    labeled, num_features = ndimage.label(binary_map)
    
    if num_features == 0:
        return binary_map
    
    # Find labels touching border
    border_labels = set()
    
    # Top and bottom rows
    border_labels.update(labeled[:border_width, :].flatten())
    border_labels.update(labeled[-border_width:, :].flatten())
    
    # Left and right columns
    border_labels.update(labeled[:, :border_width].flatten())
    border_labels.update(labeled[:, -border_width:].flatten())
    
    border_labels.discard(0)  # Remove background label
    
    # Create output without border-touching components
    result = binary_map.copy()
    for label in border_labels:
        result[labeled == label] = 0
    
    return result.astype(np.uint8)


def apply_mask(
    binary_map: np.ndarray,
    valid_mask: np.ndarray
) -> np.ndarray:
    """
    Apply validity mask to change map.
    
    Sets pixels outside valid region to no-change.
    
    Args:
        binary_map: Binary change map (H, W)
        valid_mask: Mask where True indicates valid region
    
    Returns:
        Masked binary map
    """
    result = binary_map.copy()
    result[~valid_mask] = 0
    return result


def post_process_pipeline(
    binary_map: np.ndarray,
    erosion_kernel: int = 3,
    dilation_kernel: int = 3,
    min_area: int = 50,
    fill_small_holes: bool = True,
    max_hole_size: int = 100
) -> np.ndarray:
    """
    Complete post-processing pipeline.
    
    Applies multiple cleaning operations in sequence.
    
    Args:
        binary_map: Raw binary change map
        erosion_kernel: Erosion kernel size
        dilation_kernel: Dilation kernel size
        min_area: Minimum component area
        fill_small_holes: Whether to fill holes
        max_hole_size: Maximum hole size to fill
    
    Returns:
        Cleaned binary map
    """
    # Morphological cleanup
    result = morphological_cleanup(binary_map, erosion_kernel, dilation_kernel)
    
    # Fill holes
    if fill_small_holes:
        result = fill_holes(result, max_hole_size)
    
    # Filter small components
    result = filter_small_components(result, min_area)
    
    return result
