"""
Riemannian Manifold Construction Module

This module implements the construction of local Riemannian metrics from image
gradient tensors. The metric encodes local image structure at each pixel,
enabling anisotropic processing that respects image edges.

Mathematical Foundation:
    For image I ∈ ℝ^(H×W×B), the Riemannian metric at pixel x is defined as:
    
    g(x) = exp(-||∇I(x)||²_F / σ_g²) · (I + α·∇I(x)ᵀ·∇I(x))
    
    where:
    - ∇I(x) is the spatial gradient tensor at x
    - σ_g controls gradient magnitude sensitivity
    - α controls anisotropy strength
    - I is the identity matrix

Reference:
    IEEE Transactions on Geoscience and Remote Sensing
    "Riemannian Manifold Geometry for Multi-Temporal Change Detection 
     via Tangent Space Geodesics"
"""

import numpy as np
from scipy import ndimage
from typing import Tuple, Optional, Union


def compute_gradient(
    image: np.ndarray,
    method: str = 'sobel'
) -> np.ndarray:
    """
    Compute spatial gradients of the input image.
    
    Computes gradients along both spatial dimensions (x and y) for each
    spectral band, producing a gradient tensor field over the image.
    
    Args:
        image: Input image of shape (H, W) or (H, W, B) where H is height,
               W is width, and B is the number of spectral bands.
        method: Gradient computation method. Options:
               - 'sobel': Sobel operator (default, more robust to noise)
               - 'central': Central finite differences
               - 'forward': Forward finite differences
    
    Returns:
        Gradient tensor of shape (H, W, 2) for grayscale or (H, W, 2, B)
        for multi-band images. The third dimension contains [grad_x, grad_y].
    
    Example:
        >>> img = np.random.rand(256, 256, 3)
        >>> grad = compute_gradient(img)
        >>> print(grad.shape)  # (256, 256, 2, 3)
    """
    # Handle grayscale images
    if image.ndim == 2:
        image = image[:, :, np.newaxis]
    
    H, W, B = image.shape
    
    if method == 'sobel':
        # Sobel kernels for gradient computation
        # More robust to noise than simple differences
        grad_x = np.zeros((H, W, B), dtype=np.float64)
        grad_y = np.zeros((H, W, B), dtype=np.float64)
        
        for b in range(B):
            grad_x[:, :, b] = ndimage.sobel(image[:, :, b], axis=1, mode='reflect')
            grad_y[:, :, b] = ndimage.sobel(image[:, :, b], axis=0, mode='reflect')
        
        # Normalize by Sobel kernel sum (8) for interpretable gradient magnitudes
        grad_x = grad_x / 8.0
        grad_y = grad_y / 8.0
        
    elif method == 'central':
        # Central finite differences
        grad_x = np.zeros((H, W, B), dtype=np.float64)
        grad_y = np.zeros((H, W, B), dtype=np.float64)
        
        # Interior points: central differences
        grad_x[:, 1:-1, :] = (image[:, 2:, :] - image[:, :-2, :]) / 2.0
        grad_y[1:-1, :, :] = (image[2:, :, :] - image[:-2, :, :]) / 2.0
        
        # Boundary points: forward/backward differences
        grad_x[:, 0, :] = image[:, 1, :] - image[:, 0, :]
        grad_x[:, -1, :] = image[:, -1, :] - image[:, -2, :]
        grad_y[0, :, :] = image[1, :, :] - image[0, :, :]
        grad_y[-1, :, :] = image[-1, :, :] - image[-2, :, :]
        
    elif method == 'forward':
        # Forward finite differences
        grad_x = np.zeros((H, W, B), dtype=np.float64)
        grad_y = np.zeros((H, W, B), dtype=np.float64)
        
        grad_x[:, :-1, :] = image[:, 1:, :] - image[:, :-1, :]
        grad_y[:-1, :, :] = image[1:, :, :] - image[:-1, :, :]
        
    else:
        raise ValueError(f"Unknown gradient method: {method}. "
                        f"Choose from 'sobel', 'central', or 'forward'.")
    
    # Stack gradients: shape (H, W, 2, B)
    gradient = np.stack([grad_x, grad_y], axis=2)
    
    # If input was grayscale, squeeze the band dimension
    if B == 1:
        gradient = gradient[:, :, :, 0]  # (H, W, 2)
    
    return gradient


def compute_gradient_magnitude(gradient: np.ndarray) -> np.ndarray:
    """
    Compute the Frobenius norm of gradient tensors.
    
    Args:
        gradient: Gradient tensor of shape (H, W, 2) or (H, W, 2, B)
    
    Returns:
        Gradient magnitude of shape (H, W)
    """
    if gradient.ndim == 3:
        # Grayscale: (H, W, 2)
        return np.sqrt(np.sum(gradient ** 2, axis=2))
    else:
        # Multi-band: (H, W, 2, B)
        return np.sqrt(np.sum(gradient ** 2, axis=(2, 3)))


def compute_riemannian_metric(
    gradient: np.ndarray,
    sigma_g: float = 20.0,
    alpha: float = 0.5
) -> np.ndarray:
    """
    Construct the local Riemannian metric tensor from image gradients.
    
    The metric tensor at each pixel encodes local image structure:
    - In homogeneous regions: metric is approximately isotropic
    - Near edges: metric is anisotropic, penalizing movement across edges
    
    Mathematical formulation:
        g(x) = exp(-||∇I(x)||²_F / σ_g²) · (I + α·∇I(x)ᵀ·∇I(x))
    
    Args:
        gradient: Gradient tensor of shape (H, W, 2) or (H, W, 2, B)
        sigma_g: Gradient bandwidth parameter. Controls sensitivity to 
                gradient magnitude. Larger values = more uniform metrics.
                Typical range: [10, 50], default: 20
        alpha: Gradient weighting parameter. Controls anisotropy strength.
               α=0 gives isotropic metric, α>0 adds edge alignment.
               Typical range: [0.1, 1.0], default: 0.5
    
    Returns:
        Metric tensor field of shape (H, W, 2, 2). Each (2, 2) matrix is
        a positive definite metric tensor encoding local geometry.
    
    Example:
        >>> grad = compute_gradient(image)
        >>> metric = compute_riemannian_metric(grad, sigma_g=20.0, alpha=0.5)
        >>> print(metric.shape)  # (256, 256, 2, 2)
    """
    # Get spatial dimensions
    H, W = gradient.shape[:2]
    
    # Compute Frobenius norm squared
    grad_norm_sq = compute_gradient_magnitude(gradient) ** 2
    
    # Exponential weighting based on gradient magnitude
    # High gradients (edges) -> lower weight -> metric influenced more by gradient structure
    exp_weight = np.exp(-grad_norm_sq / (sigma_g ** 2))
    
    # Initialize metric tensor with identity
    metric = np.zeros((H, W, 2, 2), dtype=np.float64)
    metric[:, :, 0, 0] = 1.0
    metric[:, :, 1, 1] = 1.0
    
    # Add anisotropic term: α * ∇I(x)ᵀ * ∇I(x)
    if gradient.ndim == 3:
        # Grayscale: (H, W, 2)
        # Outer product: g_ij = grad_i * grad_j
        metric[:, :, 0, 0] += alpha * gradient[:, :, 0] ** 2
        metric[:, :, 0, 1] += alpha * gradient[:, :, 0] * gradient[:, :, 1]
        metric[:, :, 1, 0] += alpha * gradient[:, :, 0] * gradient[:, :, 1]
        metric[:, :, 1, 1] += alpha * gradient[:, :, 1] ** 2
    else:
        # Multi-band: (H, W, 2, B) -> sum outer products across bands
        for b in range(gradient.shape[3]):
            metric[:, :, 0, 0] += alpha * gradient[:, :, 0, b] ** 2
            metric[:, :, 0, 1] += alpha * gradient[:, :, 0, b] * gradient[:, :, 1, b]
            metric[:, :, 1, 0] += alpha * gradient[:, :, 0, b] * gradient[:, :, 1, b]
            metric[:, :, 1, 1] += alpha * gradient[:, :, 1, b] ** 2
    
    # Apply exponential weighting
    metric *= exp_weight[:, :, np.newaxis, np.newaxis]
    
    return metric


def smooth_metric(
    metric: np.ndarray,
    sigma: float = 2.0,
    neighbor_size: int = 5
) -> np.ndarray:
    """
    Smooth the metric tensor field using Gaussian filtering.
    
    Ensures smooth variation of the Riemannian metric across the image,
    improving numerical stability of subsequent operations.
    
    Args:
        metric: Metric tensor of shape (H, W, 2, 2)
        sigma: Standard deviation for Gaussian kernel
        neighbor_size: Size of the neighborhood (not used with Gaussian,
                      kept for API compatibility)
    
    Returns:
        Smoothed metric tensor of same shape (H, W, 2, 2)
    """
    H, W = metric.shape[:2]
    smoothed = np.zeros_like(metric)
    
    # Smooth each component of the metric tensor independently
    for i in range(2):
        for j in range(2):
            smoothed[:, :, i, j] = ndimage.gaussian_filter(
                metric[:, :, i, j], sigma=sigma, mode='reflect'
            )
    
    # Ensure positive definiteness after smoothing
    # by enforcing symmetry and positive eigenvalues
    smoothed = ensure_positive_definite(smoothed)
    
    return smoothed


def ensure_positive_definite(
    metric: np.ndarray,
    eps: float = 1e-6
) -> np.ndarray:
    """
    Ensure metric tensors are symmetric positive definite.
    
    For numerical stability, we enforce:
    1. Symmetry: g_ij = g_ji
    2. Positive definiteness: all eigenvalues > eps
    
    Args:
        metric: Metric tensor of shape (H, W, 2, 2)
        eps: Minimum eigenvalue threshold
    
    Returns:
        Corrected positive definite metric tensor
    """
    H, W = metric.shape[:2]
    
    # Enforce symmetry
    metric_sym = (metric + np.transpose(metric, (0, 1, 3, 2))) / 2.0
    
    # For 2x2 matrices, eigenvalues are:
    # λ = (trace ± sqrt(trace² - 4*det)) / 2
    # We can check positive definiteness via trace > 0 and det > 0
    
    trace = metric_sym[:, :, 0, 0] + metric_sym[:, :, 1, 1]
    det = (metric_sym[:, :, 0, 0] * metric_sym[:, :, 1, 1] - 
           metric_sym[:, :, 0, 1] * metric_sym[:, :, 1, 0])
    
    # Fix non-positive definite matrices by adding eps*I
    needs_fix = (det <= eps) | (trace <= eps)
    
    if np.any(needs_fix):
        metric_sym[needs_fix, 0, 0] += eps
        metric_sym[needs_fix, 1, 1] += eps
    
    return metric_sym


def compute_structure_tensor(
    image: np.ndarray,
    sigma_d: float = 1.0,
    sigma_i: float = 2.0
) -> np.ndarray:
    """
    Compute the structure tensor (second-moment matrix) of the image.
    
    Alternative to gradient-based metric that captures local orientation
    and anisotropy more robustly.
    
    Args:
        image: Input image (H, W) or (H, W, B)
        sigma_d: Derivative scale (Gaussian pre-smoothing)
        sigma_i: Integration scale (structure tensor smoothing)
    
    Returns:
        Structure tensor of shape (H, W, 2, 2)
    """
    if image.ndim == 2:
        image = image[:, :, np.newaxis]
    
    H, W, B = image.shape
    
    # Initialize structure tensor
    S = np.zeros((H, W, 2, 2), dtype=np.float64)
    
    for b in range(B):
        # Compute gradients with pre-smoothing
        img_smooth = ndimage.gaussian_filter(image[:, :, b], sigma=sigma_d)
        Ix = ndimage.sobel(img_smooth, axis=1) / 8.0
        Iy = ndimage.sobel(img_smooth, axis=0) / 8.0
        
        # Compute products and integrate
        S[:, :, 0, 0] += ndimage.gaussian_filter(Ix * Ix, sigma=sigma_i)
        S[:, :, 0, 1] += ndimage.gaussian_filter(Ix * Iy, sigma=sigma_i)
        S[:, :, 1, 0] += ndimage.gaussian_filter(Ix * Iy, sigma=sigma_i)
        S[:, :, 1, 1] += ndimage.gaussian_filter(Iy * Iy, sigma=sigma_i)
    
    return S


def metric_to_conductivity(
    metric: np.ndarray,
    method: str = 'inverse'
) -> np.ndarray:
    """
    Convert Riemannian metric to diffusion conductivity tensor.
    
    For anisotropic diffusion, the conductivity should be inverse to
    the metric: high metric (strong gradients) -> low conductivity.
    
    Args:
        metric: Metric tensor (H, W, 2, 2)
        method: Conversion method: 'inverse' or 'exponential'
    
    Returns:
        Conductivity tensor (H, W, 2, 2)
    """
    H, W = metric.shape[:2]
    
    if method == 'inverse':
        # Compute matrix inverse for each pixel
        conductivity = np.zeros_like(metric)
        for i in range(H):
            for j in range(W):
                try:
                    conductivity[i, j] = np.linalg.inv(metric[i, j])
                except np.linalg.LinAlgError:
                    # Fallback to identity if singular
                    conductivity[i, j] = np.eye(2)
                    
    elif method == 'exponential':
        # Exponential decay: C = exp(-β * M)
        # Approximate for small beta
        conductivity = np.eye(2) - 0.1 * (metric - np.eye(2))
        conductivity = ensure_positive_definite(conductivity)
        
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return conductivity
