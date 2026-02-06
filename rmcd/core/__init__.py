"""
RMCD Core Module

Contains the main components for Riemannian manifold-based change detection:
- manifold: Riemannian metric construction
- laplacian: Graph Laplacian computation
- spectral: Eigendecomposition and diffusion maps
- alignment: Tangent space alignment
- distance: Geodesic distance computation
- detector: Main RMCDDetector class
"""

from rmcd.core.detector import RMCDDetector
from rmcd.core.manifold import compute_gradient, compute_riemannian_metric
from rmcd.core.laplacian import compute_affinity_matrix, compute_normalized_laplacian
from rmcd.core.spectral import compute_eigenpairs, compute_diffusion_coordinates
from rmcd.core.alignment import orthogonal_procrustes, align_embeddings
from rmcd.core.distance import compute_diffusion_distance, compute_multiscale_distance

__all__ = [
    "RMCDDetector",
    "compute_gradient",
    "compute_riemannian_metric",
    "compute_affinity_matrix",
    "compute_normalized_laplacian",
    "compute_eigenpairs",
    "compute_diffusion_coordinates",
    "orthogonal_procrustes",
    "align_embeddings",
    "compute_diffusion_distance",
    "compute_multiscale_distance",
]
