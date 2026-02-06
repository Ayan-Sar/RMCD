"""
Geodesic Distance Computation Module

This module implements the computation of geodesic distances between bitemporal
images using diffusion distances in the spectral embedding space. The diffusion
distance approximates the true geodesic distance on the underlying manifold.

Mathematical Foundation:
    The diffusion distance at time t between points x_i and x_j is:
    
    D_t²(x_i, x_j) = Σ_k exp(-2λ_k t) · (φ_k(x_i) - φ_k(x_j))²
    
    For change detection, we compute:
    D_t(x) = ||Ψ_t^(1)(x) - Ψ_t^(2)(x)||_2
    
    where Ψ_t^(1) and Ψ_t^(2) are aligned diffusion coordinates from images 1 and 2.

Reference:
    Coifman, R. R., & Lafon, S. (2006). "Diffusion maps."
    Applied and Computational Harmonic Analysis, 21(1), 5-30.
"""

import numpy as np
from typing import Tuple, Optional, Union, List


def compute_diffusion_distance(
    coords1: np.ndarray,
    coords2: np.ndarray,
    per_pixel: bool = True
) -> np.ndarray:
    """
    Compute diffusion distance between two sets of coordinates.
    
    For change detection, this measures the geodesic-like distance between
    corresponding pixels in two temporal images.
    
    Args:
        coords1: Diffusion coordinates from image 1 (N, K) or (H, W, K)
        coords2: Diffusion coordinates from image 2, aligned to coords1
                Same shape as coords1
        per_pixel: If True, compute distance per pixel (return N,)
                  If False, compute single distance for entire image (return scalar)
    
    Returns:
        If per_pixel=True: Distance map of shape (N,) or (H, W)
        If per_pixel=False: Single scalar distance
    
    Example:
        >>> coords1 = spectral_embedding(L1)[0]  # (N, K)
        >>> coords2_aligned = align_embeddings(coords2, coords1, R)
        >>> distance_map = compute_diffusion_distance(coords1, coords2_aligned)
        >>> distance_map = distance_map.reshape(H, W)
    """
    original_shape = coords1.shape[:-1]
    
    # Flatten if 3D
    if coords1.ndim == 3:
        H, W, K = coords1.shape
        coords1 = coords1.reshape(-1, K)
        coords2 = coords2.reshape(-1, K)
    
    if per_pixel:
        # L2 distance per pixel: ||Ψ₁(x) - Ψ₂(x)||₂
        distances = np.linalg.norm(coords1 - coords2, axis=1)
        
        # Reshape to original spatial dimensions if needed
        if len(original_shape) == 2:
            distances = distances.reshape(original_shape)
            
        return distances
    else:
        # Global distance: ||Ψ₁ - Ψ₂||_F
        return np.linalg.norm(coords1 - coords2)


def compute_weighted_diffusion_distance(
    coords1: np.ndarray,
    coords2: np.ndarray,
    weights: np.ndarray
) -> np.ndarray:
    """
    Compute weighted diffusion distance with per-dimension weights.
    
    Allows emphasizing certain eigenvector dimensions based on their
    importance (e.g., eigenvalue magnitude, variance explained).
    
    Args:
        coords1: First coordinates (N, K)
        coords2: Second coordinates (N, K)
        weights: Per-dimension weights (K,)
    
    Returns:
        Weighted distance map (N,)
    """
    weighted_coords1 = coords1 * weights[np.newaxis, :]
    weighted_coords2 = coords2 * weights[np.newaxis, :]
    
    return np.linalg.norm(weighted_coords1 - weighted_coords2, axis=1)


def compute_multiscale_distance(
    coords_list1: List[np.ndarray],
    coords_list2: List[np.ndarray],
    weights: Optional[np.ndarray] = None,
    aggregation: str = 'weighted_sum'
) -> np.ndarray:
    """
    Compute multi-scale diffusion distance from coordinates at multiple times.
    
    Multi-scale analysis captures changes at different spatial frequencies,
    from fine local detail to coarse global structure.
    
    Args:
        coords_list1: List of coordinate arrays from image 1 at different
                     diffusion times [(N, K), (N, K), ...]
        coords_list2: Corresponding list from image 2
        weights: Optional weights per scale. If None, use adaptive weighting
                based on per-scale variance
        aggregation: How to combine scales:
                    'weighted_sum' = weighted sum of distances (default)
                    'max' = maximum across scales
                    'concat' = concatenate and compute distance
    
    Returns:
        Combined distance map (N,)
    """
    n_scales = len(coords_list1)
    N = coords_list1[0].shape[0]
    
    # Compute per-scale distances
    scale_distances = np.zeros((N, n_scales))
    for s in range(n_scales):
        scale_distances[:, s] = compute_diffusion_distance(
            coords_list1[s], coords_list2[s], per_pixel=True
        )
    
    # Determine weights if not provided
    if weights is None:
        # Adaptive weighting: more weight to scales with higher variance
        variances = np.var(scale_distances, axis=0)
        weights = variances / (np.sum(variances) + 1e-10)
    
    # Aggregate across scales
    if aggregation == 'weighted_sum':
        combined = np.sum(scale_distances * weights[np.newaxis, :], axis=1)
        
    elif aggregation == 'max':
        combined = np.max(scale_distances, axis=1)
        
    elif aggregation == 'concat':
        # Concatenate all scales and compute single distance
        concat1 = np.hstack(coords_list1)
        concat2 = np.hstack(coords_list2)
        combined = compute_diffusion_distance(concat1, concat2, per_pixel=True)
        
    else:
        raise ValueError(f"Unknown aggregation: {aggregation}")
    
    return combined


def compute_directional_distance(
    coords1: np.ndarray,
    coords2: np.ndarray,
    direction: np.ndarray
) -> np.ndarray:
    """
    Compute distance along a specific direction in embedding space.
    
    Useful for detecting specific types of changes that correlate with
    certain eigenvector directions.
    
    Args:
        coords1: First coordinates (N, K)
        coords2: Second coordinates (N, K)
        direction: Unit direction vector (K,)
    
    Returns:
        Signed distance along direction (N,)
    """
    direction = direction / (np.linalg.norm(direction) + 1e-10)
    diff = coords1 - coords2
    
    # Project difference onto direction
    return np.dot(diff, direction)


def normalize_distance_map(
    distance_map: np.ndarray,
    method: str = 'zscore',
    clip_percentile: Optional[Tuple[float, float]] = (1, 99)
) -> np.ndarray:
    """
    Normalize distance map for consistent thresholding.
    
    Args:
        distance_map: Raw distance values (H, W) or (N,)
        method: Normalization method:
               'zscore' = subtract mean, divide by std
               'minmax' = scale to [0, 1]
               'percentile' = robust scaling using percentiles
        clip_percentile: If not None, clip values to this percentile range
    
    Returns:
        Normalized distance map, same shape as input
    """
    # Clip outliers first if requested
    if clip_percentile is not None:
        low, high = np.percentile(distance_map, clip_percentile)
        distance_map = np.clip(distance_map, low, high)
    
    if method == 'zscore':
        mean = np.mean(distance_map)
        std = np.std(distance_map)
        if std > 0:
            normalized = (distance_map - mean) / std
        else:
            normalized = distance_map - mean
            
    elif method == 'minmax':
        min_val = np.min(distance_map)
        max_val = np.max(distance_map)
        if max_val > min_val:
            normalized = (distance_map - min_val) / (max_val - min_val)
        else:
            normalized = np.zeros_like(distance_map)
            
    elif method == 'percentile':
        # Robust scaling using percentiles
        p25 = np.percentile(distance_map, 25)
        p75 = np.percentile(distance_map, 75)
        iqr = p75 - p25
        if iqr > 0:
            normalized = (distance_map - p25) / iqr
        else:
            normalized = distance_map - p25
            
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    return normalized


def compute_change_magnitude(
    coords1: np.ndarray,
    coords2: np.ndarray,
    eigenvalues: np.ndarray,
    method: str = 'standard'
) -> np.ndarray:
    """
    Compute change magnitude incorporating eigenvalue information.
    
    The eigenvalue-weighted distance emphasizes changes in low-frequency
    (global) modes over high-frequency (local) modes.
    
    Args:
        coords1: First coordinates (N, K)
        coords2: Second coordinates (N, K) 
        eigenvalues: Eigenvalues corresponding to each dimension (K,)
        method: Weighting method:
               'standard' = simple L2 distance (eigenvalue-agnostic)
               'eigenweighted' = weight by exp(-λ) (diffusion distance)
               'inverse_eigenweighted' = weight by 1/λ (emphasize low freq)
    
    Returns:
        Change magnitude (N,)
    """
    diff = coords1 - coords2
    
    if method == 'standard':
        return np.linalg.norm(diff, axis=1)
        
    elif method == 'eigenweighted':
        # This is already incorporated in diffusion coords
        # but can be applied again for emphasis
        weights = np.exp(-eigenvalues)
        weighted_diff = diff * weights[np.newaxis, :]
        return np.linalg.norm(weighted_diff, axis=1)
        
    elif method == 'inverse_eigenweighted':
        # Emphasize low-frequency (small eigenvalue) components
        weights = 1.0 / (eigenvalues + 1e-6)
        weights = weights / np.sum(weights)  # Normalize
        weighted_diff = diff * weights[np.newaxis, :]
        return np.linalg.norm(weighted_diff, axis=1)
        
    else:
        raise ValueError(f"Unknown method: {method}")


def compute_robust_distance(
    coords1: np.ndarray,
    coords2: np.ndarray,
    robust_method: str = 'huber',
    delta: float = 1.0
) -> np.ndarray:
    """
    Compute robust distance resilient to outliers.
    
    Args:
        coords1: First coordinates (N, K)
        coords2: Second coordinates (N, K)
        robust_method: Robust measure:
                      'huber' = Huber loss (quadratic near 0, linear far)
                      'tukey' = Tukey's biweight
                      'l1' = Manhattan distance (sum of abs differences)
        delta: Threshold parameter for Huber/Tukey
    
    Returns:
        Robust distance (N,)
    """
    diff = coords1 - coords2
    
    if robust_method == 'huber':
        # Huber: quadratic for small errors, linear for large
        abs_diff = np.abs(diff)
        huber = np.where(
            abs_diff <= delta,
            0.5 * diff ** 2,
            delta * (abs_diff - 0.5 * delta)
        )
        return np.sqrt(np.sum(huber, axis=1))
        
    elif robust_method == 'l1':
        # Manhattan distance
        return np.sum(np.abs(diff), axis=1)
        
    elif robust_method == 'tukey':
        # Tukey's biweight - complete rejection of large outliers
        abs_diff = np.abs(diff)
        c = delta * np.max(abs_diff)
        u = diff / c
        tukey = np.where(
            np.abs(u) <= 1,
            (c ** 2 / 6) * (1 - (1 - u ** 2) ** 3),
            c ** 2 / 6
        )
        return np.sqrt(np.sum(tukey, axis=1))
        
    else:
        raise ValueError(f"Unknown robust method: {robust_method}")


def distance_to_similarity(
    distance: np.ndarray,
    method: str = 'gaussian',
    sigma: float = None
) -> np.ndarray:
    """
    Convert distance to similarity measure.
    
    Args:
        distance: Distance values
        method: Conversion method:
               'gaussian' = exp(-d²/2σ²)
               'inverse' = 1/(1+d)
               'complement' = 1 - d/max(d)
        sigma: Bandwidth for Gaussian conversion
    
    Returns:
        Similarity values in [0, 1]
    """
    if sigma is None:
        sigma = np.std(distance)
    
    if method == 'gaussian':
        return np.exp(-(distance ** 2) / (2 * sigma ** 2))
        
    elif method == 'inverse':
        return 1.0 / (1.0 + distance)
        
    elif method == 'complement':
        max_d = np.max(distance)
        if max_d > 0:
            return 1.0 - distance / max_d
        else:
            return np.ones_like(distance)
            
    else:
        raise ValueError(f"Unknown method: {method}")


def decompose_change_direction(
    coords1: np.ndarray,
    coords2: np.ndarray,
    eigenvectors: np.ndarray = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Decompose change into magnitude and direction components.
    
    Args:
        coords1: First coordinates (N, K)
        coords2: Second coordinates (N, K)
        eigenvectors: If provided, direction is computed in original space
    
    Returns:
        Tuple of:
        - magnitude: Change magnitude (N,)
        - direction: Unit direction of change in embedding space (N, K)
    """
    diff = coords2 - coords1
    
    magnitude = np.linalg.norm(diff, axis=1)
    
    # Avoid division by zero
    safe_magnitude = np.maximum(magnitude, 1e-10)
    direction = diff / safe_magnitude[:, np.newaxis]
    
    return magnitude, direction


def spatial_coherence_distance(
    distance_map: np.ndarray,
    height: int,
    width: int,
    sigma_spatial: float = 2.0
) -> np.ndarray:
    """
    Apply spatial coherence to distance map.
    
    Smooths the distance map while preserving edges, reducing noise
    and improving detection consistency.
    
    Args:
        distance_map: Raw distance values (N,)
        height: Image height
        width: Image width
        sigma_spatial: Spatial smoothing bandwidth
    
    Returns:
        Spatially coherent distance map (N,)
    """
    from scipy.ndimage import gaussian_filter
    
    distance_2d = distance_map.reshape(height, width)
    smoothed = gaussian_filter(distance_2d, sigma=sigma_spatial)
    
    return smoothed.ravel()
