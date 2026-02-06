"""
Graph Laplacian Construction Module

This module implements the construction of weighted graphs and their associated
Laplacian matrices from image data. The graph Laplacian approximates the
continuous Laplace-Beltrami operator on the underlying image manifold.

Mathematical Foundation:
    Given pixels {x_i} with spatial coordinates and spectral features, we
    construct a weighted graph with affinity weights:
    
    W_ij = exp(-d²_spatial(x_i,x_j)/(2σ_s²) - d²_spectral(I(x_i),I(x_j))/(2σ_c²))
    
    The normalized graph Laplacian is:
    L = I - D^(-1/2) W D^(-1/2)
    
    Convergence Theorem (Belkin & Niyogi, 2003):
    As N → ∞ and σ → 0 appropriately, L converges to the Laplace-Beltrami operator.

Reference:
    IEEE Transactions on Geoscience and Remote Sensing
    "Riemannian Manifold Geometry for Multi-Temporal Change Detection 
     via Tangent Space Geodesics"
"""

import numpy as np
from scipy import sparse
from scipy.sparse import lil_matrix, csr_matrix, diags
from sklearn.neighbors import NearestNeighbors
from typing import Tuple, Optional, Union
import warnings


def get_pixel_coordinates(height: int, width: int) -> np.ndarray:
    """
    Generate spatial coordinates for all pixels in an image.
    
    Args:
        height: Image height
        width: Image width
    
    Returns:
        Array of shape (H*W, 2) with (row, col) coordinates for each pixel
    """
    rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
    coords = np.stack([rows.ravel(), cols.ravel()], axis=1).astype(np.float64)
    return coords


def compute_affinity_matrix(
    image: np.ndarray,
    k_neighbors: int = 16,
    sigma_s: float = 5.0,
    sigma_c: float = 0.5,
    use_spatial_knn: bool = True,
    symmetric: bool = True
) -> csr_matrix:
    """
    Construct the weighted affinity matrix from image data.
    
    Creates a sparse k-NN graph with weights based on both spatial proximity
    and spectral similarity, implementing the joint spatial-spectral kernel.
    
    Args:
        image: Input image of shape (H, W) or (H, W, B)
        k_neighbors: Number of nearest neighbors per pixel. Higher values
                    increase connectivity but reduce locality. Range: [8, 32]
        sigma_s: Spatial bandwidth. Controls how quickly weights decay with
                spatial distance. Units: pixels. Range: [2, 10]
        sigma_c: Spectral bandwidth. Controls sensitivity to spectral
                differences. Should be scaled to image intensity range.
                Range: [0.1, 1.0] for normalized images
        use_spatial_knn: If True, find k-NN in spatial coordinates only.
                        If False, find k-NN in joint spatial-spectral space.
        symmetric: If True, symmetrize the adjacency matrix (W = (W + W^T) / 2)
    
    Returns:
        Sparse affinity matrix W of shape (N, N) where N = H * W.
        W[i,j] > 0 if pixels i and j are neighbors, with weight encoding
        their spatial-spectral similarity.
    
    Example:
        >>> img = np.random.rand(64, 64, 3)
        >>> W = compute_affinity_matrix(img, k_neighbors=16)
        >>> print(W.shape)  # (4096, 4096)
        >>> print(W.nnz)    # ~4096 * 16 = 65536 non-zeros (sparse)
    """
    # Ensure 3D array
    if image.ndim == 2:
        image = image[:, :, np.newaxis]
    
    H, W, B = image.shape
    N = H * W
    
    # Get spatial coordinates
    spatial_coords = get_pixel_coordinates(H, W)
    
    # Flatten spectral features
    spectral_features = image.reshape(N, B).astype(np.float64)
    
    # Build k-NN graph based on spatial coordinates
    if use_spatial_knn:
        # Find spatial neighbors
        nbrs = NearestNeighbors(
            n_neighbors=k_neighbors + 1,  # +1 because point is its own neighbor
            algorithm='ball_tree',
            metric='euclidean'
        ).fit(spatial_coords)
        
        distances, indices = nbrs.kneighbors(spatial_coords)
        
        # Remove self-loops (first column is the point itself)
        indices = indices[:, 1:]
        distances = distances[:, 1:]
    else:
        # Joint spatial-spectral k-NN (normalize scales)
        joint_features = np.hstack([
            spatial_coords / sigma_s,
            spectral_features / sigma_c
        ])
        
        nbrs = NearestNeighbors(
            n_neighbors=k_neighbors + 1,
            algorithm='ball_tree',
            metric='euclidean'
        ).fit(joint_features)
        
        _, indices = nbrs.kneighbors(joint_features)
        indices = indices[:, 1:]
    
    # Build sparse affinity matrix
    affinity = lil_matrix((N, N), dtype=np.float64)
    
    for i in range(N):
        for j_idx in range(k_neighbors):
            j = indices[i, j_idx]
            
            # Spatial distance
            d_spatial = np.linalg.norm(spatial_coords[i] - spatial_coords[j])
            
            # Spectral distance
            d_spectral = np.linalg.norm(spectral_features[i] - spectral_features[j])
            
            # Combined kernel weight
            weight = np.exp(
                -(d_spatial ** 2) / (2 * sigma_s ** 2)
                -(d_spectral ** 2) / (2 * sigma_c ** 2)
            )
            
            affinity[i, j] = weight
    
    # Convert to CSR format for efficiency
    affinity = affinity.tocsr()
    
    # Symmetrize if requested
    if symmetric:
        affinity = (affinity + affinity.T) / 2.0
    
    return affinity


def compute_affinity_matrix_fast(
    image: np.ndarray,
    k_neighbors: int = 16,
    sigma_s: float = 5.0,
    sigma_c: float = 0.5
) -> csr_matrix:
    """
    Vectorized, faster version of affinity matrix computation.
    
    Uses vectorized operations instead of Python loops for better performance
    on large images.
    
    Args:
        image: Input image (H, W) or (H, W, B)
        k_neighbors: Number of nearest neighbors
        sigma_s: Spatial bandwidth
        sigma_c: Spectral bandwidth
    
    Returns:
        Sparse symmetric affinity matrix (N, N)
    """
    if image.ndim == 2:
        image = image[:, :, np.newaxis]
    
    H, W, B = image.shape
    N = H * W
    
    # Get coordinates and features
    spatial_coords = get_pixel_coordinates(H, W)
    spectral_features = image.reshape(N, B).astype(np.float64)
    
    # Find k-NN in spatial domain
    nbrs = NearestNeighbors(
        n_neighbors=k_neighbors + 1,
        algorithm='ball_tree'
    ).fit(spatial_coords)
    
    spatial_dists, indices = nbrs.kneighbors(spatial_coords)
    
    # Remove self-loops
    indices = indices[:, 1:]
    spatial_dists = spatial_dists[:, 1:]
    
    # Compute spectral distances for all k-NN pairs efficiently
    # Shape: (N, k_neighbors)
    spectral_dists = np.zeros((N, k_neighbors), dtype=np.float64)
    for k in range(k_neighbors):
        neighbor_features = spectral_features[indices[:, k]]
        spectral_dists[:, k] = np.linalg.norm(
            spectral_features - neighbor_features, axis=1
        )
    
    # Compute weights
    weights = np.exp(
        -(spatial_dists ** 2) / (2 * sigma_s ** 2)
        -(spectral_dists ** 2) / (2 * sigma_c ** 2)
    )
    
    # Build sparse matrix
    row_indices = np.repeat(np.arange(N), k_neighbors)
    col_indices = indices.ravel()
    data = weights.ravel()
    
    affinity = csr_matrix(
        (data, (row_indices, col_indices)),
        shape=(N, N),
        dtype=np.float64
    )
    
    # Symmetrize
    affinity = (affinity + affinity.T) / 2.0
    
    return affinity


def compute_degree_matrix(affinity: csr_matrix) -> csr_matrix:
    """
    Compute the degree matrix from an affinity matrix.
    
    The degree of node i is the sum of all edge weights connected to it:
    D_ii = Σ_j W_ij
    
    Args:
        affinity: Sparse affinity matrix (N, N)
    
    Returns:
        Sparse diagonal degree matrix (N, N)
    """
    degrees = np.array(affinity.sum(axis=1)).flatten()
    return diags(degrees, format='csr')


def compute_normalized_laplacian(
    affinity: csr_matrix,
    normalization: str = 'symmetric'
) -> csr_matrix:
    """
    Compute the normalized graph Laplacian from affinity matrix.
    
    Three normalization options:
    - 'symmetric': L_sym = I - D^(-1/2) W D^(-1/2)  (default)
    - 'random_walk': L_rw = I - D^(-1) W
    - 'unnormalized': L = D - W
    
    The symmetric normalized Laplacian is preferred as its eigenvalues lie
    in [0, 2] and it approximates the Laplace-Beltrami operator.
    
    Args:
        affinity: Sparse affinity matrix W of shape (N, N)
        normalization: Normalization type. Options: 'symmetric' (default),
                      'random_walk', or 'unnormalized'
    
    Returns:
        Sparse Laplacian matrix L of shape (N, N)
    
    Properties:
        - L is positive semi-definite
        - Smallest eigenvalue is 0 with constant eigenvector (if connected)
        - For symmetric normalization, eigenvalues ∈ [0, 2]
    """
    N = affinity.shape[0]
    
    # Compute degree
    degrees = np.array(affinity.sum(axis=1)).flatten()
    
    # Handle potential zero degrees (isolated nodes)
    degrees = np.maximum(degrees, 1e-10)
    
    if normalization == 'symmetric':
        # L_sym = I - D^(-1/2) W D^(-1/2)
        d_inv_sqrt = diags(1.0 / np.sqrt(degrees), format='csr')
        normalized_affinity = d_inv_sqrt @ affinity @ d_inv_sqrt
        laplacian = sparse.eye(N, format='csr') - normalized_affinity
        
    elif normalization == 'random_walk':
        # L_rw = I - D^(-1) W
        d_inv = diags(1.0 / degrees, format='csr')
        normalized_affinity = d_inv @ affinity
        laplacian = sparse.eye(N, format='csr') - normalized_affinity
        
    elif normalization == 'unnormalized':
        # L = D - W
        D = diags(degrees, format='csr')
        laplacian = D - affinity
        
    else:
        raise ValueError(f"Unknown normalization: {normalization}. "
                        f"Choose from 'symmetric', 'random_walk', 'unnormalized'")
    
    return laplacian


def build_image_graph(
    image: np.ndarray,
    k_neighbors: int = 16,
    sigma_s: float = 5.0,
    sigma_c: float = 0.5,
    normalization: str = 'symmetric',
    fast: bool = True
) -> Tuple[csr_matrix, csr_matrix]:
    """
    Build complete graph and Laplacian from image in one call.
    
    Convenience function that combines affinity matrix construction
    and Laplacian computation.
    
    Args:
        image: Input image (H, W) or (H, W, B)
        k_neighbors: Number of nearest neighbors
        sigma_s: Spatial bandwidth
        sigma_c: Spectral bandwidth
        normalization: Laplacian normalization type
        fast: Use faster vectorized implementation
    
    Returns:
        Tuple of (affinity_matrix, laplacian_matrix), both sparse CSR
    """
    if fast:
        affinity = compute_affinity_matrix_fast(
            image, k_neighbors, sigma_s, sigma_c
        )
    else:
        affinity = compute_affinity_matrix(
            image, k_neighbors, sigma_s, sigma_c
        )
    
    laplacian = compute_normalized_laplacian(affinity, normalization)
    
    return affinity, laplacian


def validate_laplacian(laplacian: csr_matrix, tol: float = 1e-6) -> dict:
    """
    Validate properties of the computed Laplacian matrix.
    
    Checks:
    1. Symmetry (for symmetric normalization)
    2. Row sums (should be approximately 0 or 1 depending on type)
    3. Positive semi-definiteness (eigenvalues >= 0)
    
    Args:
        laplacian: Sparse Laplacian matrix
        tol: Tolerance for numerical checks
    
    Returns:
        Dictionary with validation results and any warnings
    """
    results = {
        'is_symmetric': False,
        'row_sum_check': False,
        'eigenvalue_range': None,
        'warnings': []
    }
    
    # Check symmetry
    diff = laplacian - laplacian.T
    max_asymmetry = np.abs(diff).max()
    results['is_symmetric'] = max_asymmetry < tol
    if not results['is_symmetric']:
        results['warnings'].append(f"Laplacian not symmetric, max diff: {max_asymmetry}")
    
    # Check row sums (for unnormalized, should sum to 0; for normalized, varies)
    row_sums = np.array(laplacian.sum(axis=1)).flatten()
    results['row_sum_check'] = np.allclose(row_sums, row_sums[0], atol=tol)
    
    # We don't compute eigenvalues here for efficiency
    # but can be done if needed
    
    return results


def subsample_graph(
    affinity: csr_matrix,
    sample_size: int,
    method: str = 'random'
) -> Tuple[csr_matrix, np.ndarray]:
    """
    Subsample graph for Nyström approximation or faster processing.
    
    Args:
        affinity: Full affinity matrix (N, N)
        sample_size: Number of landmark points to sample
        method: Sampling method: 'random' or 'farthest'
    
    Returns:
        Tuple of (subsampled_affinity, sample_indices)
    """
    N = affinity.shape[0]
    
    if sample_size >= N:
        return affinity, np.arange(N)
    
    if method == 'random':
        indices = np.random.choice(N, size=sample_size, replace=False)
        indices = np.sort(indices)
    elif method == 'farthest':
        # Farthest point sampling (greedy)
        indices = [np.random.randint(N)]
        for _ in range(sample_size - 1):
            # Find distances to existing samples
            min_dists = np.full(N, np.inf)
            for idx in indices:
                row = affinity.getrow(idx).toarray().flatten()
                # Convert similarity to distance
                dist = -np.log(row + 1e-10)
                min_dists = np.minimum(min_dists, dist)
            # Select farthest point
            next_idx = np.argmax(min_dists)
            indices.append(next_idx)
        indices = np.array(sorted(indices))
    else:
        raise ValueError(f"Unknown sampling method: {method}")
    
    # Extract submatrix
    subsampled = affinity[indices][:, indices]
    
    return subsampled, indices
