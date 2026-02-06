"""
Tangent Space Alignment Module

This module implements alignment of tangent spaces from different manifolds
using Procrustes analysis. For change detection, we need to compare diffusion
coordinates from two different images (manifolds), which requires aligning
their intrinsic coordinate systems.

Mathematical Foundation:
    Given tangent space bases B₁ and B₂ from two manifolds, find optimal
    rotation R* that minimizes alignment error:
    
    R* = argmin_R ||B₁R - B₂||_F
    
    Solution via Orthogonal Procrustes:
    B₁ᵀB₂ = UΣVᵀ  (SVD)
    R* = UVᵀ

Reference:
    IEEE Transactions on Geoscience and Remote Sensing
    "Riemannian Manifold Geometry for Multi-Temporal Change Detection 
     via Tangent Space Geodesics"
"""

import numpy as np
from scipy.linalg import svd, orthogonal_procrustes
from typing import Tuple, Optional, Union


def select_reference_point(
    image: np.ndarray,
    method: str = 'center',
    mask: Optional[np.ndarray] = None
) -> Tuple[int, int]:
    """
    Select a reference point for tangent space computation.
    
    The reference point should be in a stable, unchanging region to provide
    a reliable anchor for manifold alignment.
    
    Args:
        image: Input image (H, W) or (H, W, B)
        method: Selection strategy:
               'center' = image center (default, simple and often effective)
               'stable' = point with minimum gradient magnitude (stable region)
               'mean' = center of mass for brightness-weighted selection
        mask: Optional binary mask (H, W) where True indicates valid regions
    
    Returns:
        Tuple (row, col) of reference point coordinates
    """
    if image.ndim == 3:
        H, W, B = image.shape
    else:
        H, W = image.shape
    
    if method == 'center':
        row, col = H // 2, W // 2
        
    elif method == 'stable':
        # Find point with minimum gradient (most homogeneous region)
        from rmcd.core.manifold import compute_gradient, compute_gradient_magnitude
        
        gradient = compute_gradient(image)
        grad_mag = compute_gradient_magnitude(gradient)
        
        if mask is not None:
            grad_mag[~mask] = np.inf
        
        # Use smoothed gradient to avoid noise
        from scipy.ndimage import gaussian_filter
        grad_mag_smooth = gaussian_filter(grad_mag, sigma=5)
        
        flat_idx = np.argmin(grad_mag_smooth)
        row, col = np.unravel_index(flat_idx, (H, W))
        
    elif method == 'mean':
        # Brightness-weighted center of mass
        if image.ndim == 3:
            brightness = np.mean(image, axis=2)
        else:
            brightness = image.astype(float)
        
        if mask is not None:
            brightness = brightness * mask
        
        total = np.sum(brightness)
        if total > 0:
            rows, cols = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
            row = int(np.sum(rows * brightness) / total)
            col = int(np.sum(cols * brightness) / total)
        else:
            row, col = H // 2, W // 2
            
    else:
        raise ValueError(f"Unknown reference point method: {method}")
    
    # Ensure within bounds
    row = max(0, min(row, H - 1))
    col = max(0, min(col, W - 1))
    
    return row, col


def get_neighborhood_indices(
    center_idx: int,
    height: int,
    width: int,
    radius: int = None,
    n_samples: int = None,
    fraction: float = 0.1
) -> np.ndarray:
    """
    Get indices of pixels in neighborhood around a center point.
    
    Args:
        center_idx: Flattened index of center point
        height: Image height
        width: Image width
        radius: Neighborhood radius in pixels
        n_samples: Number of samples to select (if None, use all in radius)
        fraction: Fraction of image to use as neighborhood (if radius=None)
    
    Returns:
        Array of flattened indices for neighborhood pixels
    """
    N = height * width
    center_row, center_col = center_idx // width, center_idx % width
    
    # Determine radius
    if radius is None:
        radius = int(min(height, width) * fraction / 2)
    radius = max(1, radius)
    
    # Get all pixels in square neighborhood
    row_min = max(0, center_row - radius)
    row_max = min(height, center_row + radius + 1)
    col_min = max(0, center_col - radius)
    col_max = min(width, center_col + radius + 1)
    
    rows, cols = np.meshgrid(
        np.arange(row_min, row_max),
        np.arange(col_min, col_max),
        indexing='ij'
    )
    
    # Optional: filter to circular neighborhood
    distances = np.sqrt((rows - center_row)**2 + (cols - center_col)**2)
    mask = distances <= radius
    
    rows = rows[mask].ravel()
    cols = cols[mask].ravel()
    
    indices = rows * width + cols
    
    # Subsample if too many
    if n_samples is not None and len(indices) > n_samples:
        idx = np.random.choice(len(indices), n_samples, replace=False)
        indices = indices[idx]
    
    return indices


def compute_tangent_basis(
    diffusion_coords: np.ndarray,
    reference_idx: int,
    tangent_dim: int = 10,
    neighborhood_fraction: float = 0.1,
    height: int = None,
    width: int = None
) -> np.ndarray:
    """
    Compute tangent space basis at reference point using local PCA.
    
    The tangent space at a point on the manifold is estimated by performing
    PCA on the local neighborhood of that point in the embedding space.
    
    Args:
        diffusion_coords: Diffusion coordinates (N, K) or (H, W, K)
        reference_idx: Flattened index of reference point
        tangent_dim: Number of principal components (d ≤ K)
        neighborhood_fraction: Fraction of image to use as neighborhood
        height: Image height (required if diffusion_coords is flattened)
        width: Image width (required if diffusion_coords is flattened)
    
    Returns:
        Tangent basis matrix of shape (K, d) where columns are principal
        directions spanning the tangent space
    """
    # Handle 3D input
    if diffusion_coords.ndim == 3:
        H, W, K = diffusion_coords.shape
        diffusion_coords = diffusion_coords.reshape(-1, K)
        height, width = H, W
    else:
        N, K = diffusion_coords.shape
        if height is None or width is None:
            # Assume square image
            height = width = int(np.sqrt(N))
            if height * width != N:
                raise ValueError("Cannot infer image dimensions. "
                               "Please provide height and width.")
    
    tangent_dim = min(tangent_dim, K)
    
    # Get neighborhood indices
    neighborhood_idx = get_neighborhood_indices(
        reference_idx, height, width,
        fraction=neighborhood_fraction
    )
    
    if len(neighborhood_idx) < tangent_dim + 1:
        # Not enough samples, use larger neighborhood
        neighborhood_idx = get_neighborhood_indices(
            reference_idx, height, width,
            fraction=0.3
        )
    
    # Extract neighborhood coordinates
    neighborhood_coords = diffusion_coords[neighborhood_idx]
    
    # Center the data
    center = np.mean(neighborhood_coords, axis=0)
    centered_coords = neighborhood_coords - center
    
    # Compute covariance matrix
    cov = (centered_coords.T @ centered_coords) / len(neighborhood_idx)
    
    # Eigendecomposition (for PCA)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    
    # Sort by decreasing eigenvalue
    sort_idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[sort_idx]
    eigenvectors = eigenvectors[:, sort_idx]
    
    # Take top tangent_dim directions
    tangent_basis = eigenvectors[:, :tangent_dim]
    
    return tangent_basis


def orthogonal_procrustes_alignment(
    basis1: np.ndarray,
    basis2: np.ndarray
) -> Tuple[np.ndarray, float]:
    """
    Compute optimal orthogonal transformation aligning two bases.
    
    Finds rotation matrix R* minimizing ||B₁R - B₂||_F
    
    Args:
        basis1: First tangent basis (K, d)
        basis2: Second tangent basis (K, d)
    
    Returns:
        Tuple of:
        - R: Optimal rotation matrix (d, d)
        - scale: Optimal scaling factor (for Procrustes with scaling)
    
    Mathematical solution:
        B₁ᵀB₂ = UΣVᵀ
        R* = UVᵀ
    """
    # Use scipy's orthogonal_procrustes for robustness
    R, scale = orthogonal_procrustes(basis1, basis2)
    
    return R, scale


def align_embeddings(
    coords1: np.ndarray,
    coords2: np.ndarray,
    rotation: np.ndarray
) -> np.ndarray:
    """
    Apply rotation to align first embedding to second.
    
    Args:
        coords1: First diffusion coordinates (N, K)
        coords2: Second diffusion coordinates (N, K) - for reference
        rotation: Rotation matrix (K, K) or (d, d) if projecting
    
    Returns:
        Aligned coordinates (N, K) that can be compared to coords2
    """
    # If rotation is smaller than coords, we need to project first
    if rotation.shape[0] < coords1.shape[1]:
        # This shouldn't happen with full alignment
        # But handle gracefully by truncating coords
        coords1 = coords1[:, :rotation.shape[0]]
    
    aligned = coords1 @ rotation
    
    return aligned


def compute_alignment(
    coords1: np.ndarray,
    coords2: np.ndarray,
    height: int,
    width: int,
    reference_method: str = 'center',
    tangent_dim: int = 10,
    neighborhood_fraction: float = 0.1,
    full_rotation: bool = True
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Complete alignment pipeline: reference selection, basis computation, Procrustes.
    
    This is the main function for aligning two sets of diffusion coordinates
    from bitemporal images for change detection.
    
    Args:
        coords1: Diffusion coordinates from image 1 (N, K)
        coords2: Diffusion coordinates from image 2 (N, K)
        height: Image height
        width: Image width
        reference_method: Method for selecting reference point
        tangent_dim: Dimension of tangent space
        neighborhood_fraction: Fraction of image for neighborhood
        full_rotation: If True, compute full K×K rotation. If False,
                      compute d×d rotation in tangent subspace.
    
    Returns:
        Tuple of:
        - aligned1: Aligned coordinates from image 1 (N, K')
        - coords2: Original or projected coordinates from image 2 (N, K')
        - info: Dictionary with alignment information
    """
    N, K = coords1.shape
    
    # Select reference point (same for both images)
    # Use center of image for simplicity
    reference_row, reference_col = height // 2, width // 2
    reference_idx = reference_row * width + reference_col
    
    # Compute tangent bases
    basis1 = compute_tangent_basis(
        coords1, reference_idx, tangent_dim,
        neighborhood_fraction, height, width
    )
    basis2 = compute_tangent_basis(
        coords2, reference_idx, tangent_dim,
        neighborhood_fraction, height, width
    )
    
    if full_rotation:
        # Extend bases to full K dimensions using QR completion
        Q1, R1 = np.linalg.qr(
            np.hstack([basis1, np.random.randn(K, K - tangent_dim)])
        )
        Q2, R2 = np.linalg.qr(
            np.hstack([basis2, np.random.randn(K, K - tangent_dim)])
        )
        
        # Compute rotation between full bases
        rotation, scale = orthogonal_procrustes_alignment(Q1, Q2)
        
        # Align coords1
        aligned1 = coords1 @ rotation
        output_coords2 = coords2
        
    else:
        # Work in tangent subspace only
        rotation, scale = orthogonal_procrustes_alignment(basis1, basis2)
        
        # Project coords to tangent spaces
        proj1 = coords1 @ basis1
        proj2 = coords2 @ basis2
        
        # Align in tangent space
        aligned1 = proj1 @ rotation
        output_coords2 = proj2
    
    info = {
        'reference_idx': reference_idx,
        'reference_point': (reference_row, reference_col),
        'tangent_dim': tangent_dim,
        'rotation_scale': scale,
        'full_rotation': full_rotation
    }
    
    return aligned1, output_coords2, info


def parallel_transport(
    vector: np.ndarray,
    path_coords: np.ndarray,
    metric: np.ndarray = None
) -> np.ndarray:
    """
    Approximate parallel transport of a vector along a path.
    
    Schild's Ladder approximation for discrete manifolds.
    
    Args:
        vector: Tangent vector to transport (K,)
        path_coords: Coordinates along the path (n_steps, K)
        metric: Optional metric tensors along path (n_steps, K, K)
    
    Returns:
        Transported vector at end of path (K,)
    """
    # Simple approximation: use logarithmic map composition
    # P_{p→q}(v) ≈ v (flat metric assumption)
    
    if metric is None:
        # Flat transport (identity)
        return vector
    
    # For non-flat metrics, use iterative parallel transport
    n_steps = len(path_coords)
    transported = vector.copy()
    
    for i in range(n_steps - 1):
        # Local transport step
        local_dir = path_coords[i + 1] - path_coords[i]
        local_dir = local_dir / (np.linalg.norm(local_dir) + 1e-10)
        
        # Project transported vector to be orthogonal to direction
        # (simplified transport)
        transported = transported - np.dot(transported, local_dir) * local_dir
        transported = transported / (np.linalg.norm(transported) + 1e-10) * np.linalg.norm(vector)
    
    return transported


def compute_alignment_error(
    coords1: np.ndarray,
    coords2: np.ndarray,
    rotation: np.ndarray,
    mask: np.ndarray = None
) -> dict:
    """
    Compute alignment quality metrics.
    
    Args:
        coords1: First coordinates (N, K)
        coords2: Second coordinates (N, K)
        rotation: Alignment rotation (K, K)
        mask: Optional mask for evaluating on subset
    
    Returns:
        Dictionary with:
        - 'mean_error': Mean alignment error
        - 'max_error': Maximum alignment error
        - 'std_error': Standard deviation of error
    """
    aligned1 = coords1 @ rotation
    
    # Point-wise errors
    errors = np.linalg.norm(aligned1 - coords2, axis=1)
    
    if mask is not None:
        errors = errors[mask.ravel()]
    
    return {
        'mean_error': np.mean(errors),
        'max_error': np.max(errors),
        'std_error': np.std(errors),
        'median_error': np.median(errors)
    }
