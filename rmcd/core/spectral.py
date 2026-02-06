"""
Spectral Decomposition and Diffusion Maps Module

This module implements eigendecomposition of the graph Laplacian and
construction of diffusion map embeddings. The eigenfunctions of the
Laplacian capture the intrinsic geometry of the image manifold at
multiple scales.

Mathematical Foundation:
    The graph Laplacian L has eigendecomposition:
    L φ_k = λ_k φ_k
    
    with eigenvalues 0 = λ_0 < λ_1 ≤ ... ≤ λ_{N-1}
    
    Diffusion coordinates at time t embed points as:
    Ψ_t(x_i) = [e^(-λ_1 t) φ_1(i), e^(-λ_2 t) φ_2(i), ..., e^(-λ_K t) φ_K(i)]
    
    The diffusion distance approximates geodesic distance:
    D_t(x_i, x_j) = ||Ψ_t(x_i) - Ψ_t(x_j)||_2 ≈ d_M(x_i, x_j) for small t

Reference:
    Coifman, R. R., & Lafon, S. (2006). "Diffusion maps."
    Applied and Computational Harmonic Analysis, 21(1), 5-30.
"""

import numpy as np
from scipy import sparse
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh, lobpcg
from typing import Tuple, Optional, Union
import warnings


def compute_eigenpairs(
    laplacian: csr_matrix,
    num_eigenvectors: int = 30,
    which: str = 'SM',
    tol: float = 1e-6,
    maxiter: int = 1000,
    solver: str = 'arpack'
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute eigenvalues and eigenvectors of the graph Laplacian.
    
    Uses sparse eigensolvers to efficiently compute the smallest eigenvalues
    and their corresponding eigenvectors, which encode coarse-to-fine
    geometric structure of the manifold.
    
    Args:
        laplacian: Sparse Laplacian matrix of shape (N, N)
        num_eigenvectors: Number of eigenvalue-eigenvector pairs to compute.
                         First eigenvalue is always 0 with constant eigenvector.
                         Typical range: [10, 100], default: 30
        which: Which eigenvalues to find:
              'SM' = smallest magnitude (default, for normalized Laplacian)
              'LM' = largest magnitude
              'SA' = smallest algebraic (can be negative)
        tol: Convergence tolerance for eigensolver
        maxiter: Maximum number of iterations
        solver: Eigensolver backend:
               'arpack' = ARPACK (default, most robust)
               'lobpcg' = Locally Optimal Block Preconditioned Conjugate Gradient
    
    Returns:
        Tuple of:
        - eigenvalues: Array of shape (K,) in ascending order
        - eigenvectors: Array of shape (N, K) where column k is eigenvector for λ_k
    
    Example:
        >>> L = compute_normalized_laplacian(W)
        >>> eigenvalues, eigenvectors = compute_eigenpairs(L, num_eigenvectors=30)
        >>> print(eigenvalues[:5])  # [0.0, 0.01, 0.02, 0.03, 0.05]
    
    Notes:
        - For change detection, we skip the first eigenpair (λ_0=0, constant φ_0)
        - Eigenvectors are normalized to unit length
        - Runtime scales as O(K * N * nnz) where nnz is number of non-zeros in L
    """
    N = laplacian.shape[0]
    K = min(num_eigenvectors, N - 2)  # Can't compute more than N-1 eigenpairs
    
    if K <= 0:
        raise ValueError(f"Cannot compute {num_eigenvectors} eigenvectors "
                        f"from matrix of size {N}")
    
    if solver == 'arpack':
        try:
            # ARPACK is most robust, uses implicitly restarted Arnoldi
            eigenvalues, eigenvectors = eigsh(
                laplacian,
                k=K + 1,  # +1 to include the zero eigenvalue
                which=which,
                tol=tol,
                maxiter=maxiter,
                return_eigenvectors=True
            )
        except Exception as e:
            warnings.warn(f"ARPACK failed with: {e}. Trying with shift-invert.")
            # Shift-invert mode for better convergence
            eigenvalues, eigenvectors = eigsh(
                laplacian,
                k=K + 1,
                sigma=0.0,
                which='LM',
                tol=tol,
                maxiter=maxiter,
                return_eigenvectors=True
            )
            
    elif solver == 'lobpcg':
        # LOBPCG can be faster for very large matrices
        # Requires initial guess
        np.random.seed(42)
        X = np.random.randn(N, K + 1)
        
        # Orthonormalize initial guess
        X, _ = np.linalg.qr(X)
        
        try:
            eigenvalues, eigenvectors = lobpcg(
                laplacian,
                X,
                tol=tol,
                maxiter=maxiter,
                largest=False  # We want smallest eigenvalues
            )
        except Exception as e:
            warnings.warn(f"LOBPCG failed: {e}. Falling back to ARPACK.")
            return compute_eigenpairs(laplacian, num_eigenvectors, which, 
                                     tol, maxiter, 'arpack')
    else:
        raise ValueError(f"Unknown solver: {solver}. Choose 'arpack' or 'lobpcg'.")
    
    # Sort by eigenvalue magnitude (ascending)
    sort_idx = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sort_idx]
    eigenvectors = eigenvectors[:, sort_idx]
    
    # Ensure eigenvectors are normalized
    norms = np.linalg.norm(eigenvectors, axis=0)
    eigenvectors = eigenvectors / norms[np.newaxis, :]
    
    # Handle potential negative eigenvalues due to numerical precision
    # For normalized Laplacian, eigenvalues should be in [0, 2]
    eigenvalues = np.maximum(eigenvalues, 0)
    
    return eigenvalues, eigenvectors


def compute_diffusion_coordinates(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    diffusion_time: float = 3.0,
    skip_first: bool = True
) -> np.ndarray:
    """
    Compute diffusion map coordinates from Laplacian eigenpairs.
    
    The diffusion map embeds data points into Euclidean space where
    Euclidean distance equals diffusion distance on the manifold.
    
    Args:
        eigenvalues: Array of shape (K,) with K smallest eigenvalues
        eigenvectors: Array of shape (N, K) with corresponding eigenvectors
        diffusion_time: Diffusion time parameter t. Controls scale:
                       - Small t: emphasizes local structure
                       - Large t: emphasizes global structure
                       Typical range: [1, 10], default: 3
        skip_first: If True, skip the first eigenpair (λ_0=0, constant φ_0)
                   which carries no geometric information
    
    Returns:
        Diffusion coordinates of shape (N, K') where K' = K-1 if skip_first
        else K. Each row is the embedding of one data point.
    
    Mathematical formulation:
        Ψ_t(x_i) = [e^(-λ_1 t) φ_1(i), ..., e^(-λ_K t) φ_K(i)]
    
    Properties:
        ||Ψ_t(x_i) - Ψ_t(x_j)||² = D_t²(x_i, x_j) = diffusion distance squared
    """
    K = len(eigenvalues)
    
    if skip_first:
        # Skip first eigenvalue (0) and eigenvector (constant)
        eigenvalues = eigenvalues[1:]
        eigenvectors = eigenvectors[:, 1:]
        K = K - 1
    
    if K == 0:
        raise ValueError("No eigenvectors remaining after skipping first. "
                        "Increase num_eigenvectors.")
    
    # Compute diffusion weights: exp(-λ_k * t)
    diffusion_weights = np.exp(-eigenvalues * diffusion_time)
    
    # Apply weights to eigenvectors
    # Ψ_t(x_i) = [exp(-λ_1*t) * φ_1(i), exp(-λ_2*t) * φ_2(i), ...]
    diffusion_coords = eigenvectors * diffusion_weights[np.newaxis, :]
    
    return diffusion_coords


def compute_diffusion_coordinates_multiscale(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    time_scales: list = [1.0, 2.0, 4.0, 8.0],
    skip_first: bool = True
) -> list:
    """
    Compute diffusion coordinates at multiple time scales.
    
    Multi-scale analysis captures geometric structure at different
    resolutions, from fine local detail to coarse global shape.
    
    Args:
        eigenvalues: Array of eigenvalues
        eigenvectors: Array of eigenvectors
        time_scales: List of diffusion times. Typically geometric progression
                    e.g., [1, 2, 4, 8] or [0.5, 1, 2, 4]
        skip_first: Whether to skip first eigenpair
    
    Returns:
        List of diffusion coordinate arrays, one per time scale
    """
    coords_list = []
    for t in time_scales:
        coords = compute_diffusion_coordinates(
            eigenvalues, eigenvectors, diffusion_time=t, skip_first=skip_first
        )
        coords_list.append(coords)
    
    return coords_list


def estimate_intrinsic_dimension(
    eigenvalues: np.ndarray,
    method: str = 'eigengap'
) -> int:
    """
    Estimate the intrinsic dimensionality of the manifold from eigenspectrum.
    
    Args:
        eigenvalues: Array of eigenvalues in ascending order
        method: Estimation method:
               'eigengap' = location of largest gap between consecutive eigenvalues
               'cumvar' = number of eigenvalues capturing 95% of cumulative variance
               'threshold' = count eigenvalues below threshold
    
    Returns:
        Estimated intrinsic dimension
    """
    # Skip zero eigenvalue
    eigenvalues = eigenvalues[eigenvalues > 1e-10]
    
    if len(eigenvalues) < 2:
        return 1
    
    if method == 'eigengap':
        # Find largest gap
        gaps = np.diff(eigenvalues)
        # Normalize by eigenvalue magnitude
        relative_gaps = gaps / (eigenvalues[:-1] + 1e-10)
        dim = np.argmax(relative_gaps) + 1
        
    elif method == 'cumvar':
        # Cumulative variance (treating eigenvalues as variances)
        cumvar = np.cumsum(eigenvalues) / np.sum(eigenvalues)
        dim = np.searchsorted(cumvar, 0.95) + 1
        
    elif method == 'threshold':
        # Count eigenvalues significantly different from 0
        threshold = 0.1 * np.max(eigenvalues)
        dim = np.sum(eigenvalues > threshold)
        
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return max(1, dim)


def spectral_embedding(
    laplacian: csr_matrix,
    num_components: int = 30,
    diffusion_time: float = 3.0,
    solver: str = 'arpack',
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Complete spectral embedding pipeline: eigendecomposition + diffusion map.
    
    Convenience function combining eigenpair computation and diffusion
    coordinate construction.
    
    Args:
        laplacian: Sparse Laplacian matrix (N, N)
        num_components: Number of embedding dimensions (excluding trivial)
        diffusion_time: Time parameter for diffusion map
        solver: Eigensolver backend
        random_state: Random seed for reproducibility
    
    Returns:
        Tuple of:
        - embedding: Diffusion coordinates (N, num_components)
        - eigenvalues: Raw eigenvalues (num_components + 1,)
        - eigenvectors: Raw eigenvectors (N, num_components + 1)
    """
    np.random.seed(random_state)
    
    eigenvalues, eigenvectors = compute_eigenpairs(
        laplacian,
        num_eigenvectors=num_components + 1,  # +1 for trivial eigenpair
        solver=solver
    )
    
    embedding = compute_diffusion_coordinates(
        eigenvalues, eigenvectors,
        diffusion_time=diffusion_time,
        skip_first=True
    )
    
    return embedding, eigenvalues, eigenvectors


def nystrom_approximation(
    affinity_full: csr_matrix,
    sample_indices: np.ndarray,
    eigenvalues_sample: np.ndarray,
    eigenvectors_sample: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Nyström extension for out-of-sample eigenvector estimation.
    
    Extends eigenvectors computed on a subset to the full dataset,
    enabling efficient processing of large images.
    
    Args:
        affinity_full: Full affinity matrix (N, N) or (N, m) between
                      all points and sample points
        sample_indices: Indices of sample points (m,)
        eigenvalues_sample: Eigenvalues from sample (K,)
        eigenvectors_sample: Eigenvectors from sample (m, K)
    
    Returns:
        Tuple of:
        - eigenvalues: Same as input, unchanged (K,)
        - eigenvectors_full: Extended eigenvectors (N, K)
    
    Reference:
        Williams, C., & Seeger, M. (2001). "Using the Nyström method to
        speed up kernel machines."
    """
    N = affinity_full.shape[0]
    m = len(sample_indices)
    K = len(eigenvalues_sample)
    
    # Get affinity between all points and sample points
    # W_nm: (N, m) matrix
    if affinity_full.shape[1] == N:
        W_nm = affinity_full[:, sample_indices]
    else:
        W_nm = affinity_full  # Assume already (N, m)
    
    if sparse.issparse(W_nm):
        W_nm = W_nm.toarray()
    
    # Nyström extension formula:
    # φ_i(x) ≈ (1/λ_i) * Σ_j W(x, x_j) * φ_i(x_j)
    # For all points: Φ_full = W_nm @ Φ_sample @ Λ^(-1)
    
    # Avoid division by zero for small eigenvalues
    eigenvalues_inv = 1.0 / np.maximum(eigenvalues_sample, 1e-10)
    
    eigenvectors_full = W_nm @ eigenvectors_sample @ np.diag(eigenvalues_inv)
    
    # Normalize eigenvectors
    norms = np.linalg.norm(eigenvectors_full, axis=0)
    eigenvectors_full = eigenvectors_full / np.maximum(norms, 1e-10)[np.newaxis, :]
    
    return eigenvalues_sample, eigenvectors_full


def project_out_of_sample(
    new_data: np.ndarray,
    sample_data: np.ndarray,
    eigenvectors_sample: np.ndarray,
    eigenvalues_sample: np.ndarray,
    sigma: float = 1.0
) -> np.ndarray:
    """
    Project new data points onto existing spectral embedding.
    
    Useful for embedding new images using eigenvectors computed from
    a reference image or training set.
    
    Args:
        new_data: New data points (M, D)
        sample_data: Original sample data (N_sample, D)
        eigenvectors_sample: Eigenvectors from sample (N_sample, K)
        eigenvalues_sample: Eigenvalues from sample (K,)
        sigma: Kernel bandwidth for computing affinities
    
    Returns:
        Embedding of new points (M, K)
    """
    M = new_data.shape[0]
    N_sample = sample_data.shape[0]
    K = len(eigenvalues_sample)
    
    # Compute affinities between new points and sample points
    # Using Gaussian kernel
    affinities = np.zeros((M, N_sample))
    for i in range(M):
        dists = np.linalg.norm(sample_data - new_data[i], axis=1)
        affinities[i] = np.exp(-(dists ** 2) / (2 * sigma ** 2))
    
    # Normalize affinities
    affinities = affinities / np.sum(affinities, axis=1, keepdims=True)
    
    # Nyström-style extension
    eigenvalues_inv = 1.0 / np.maximum(eigenvalues_sample, 1e-10)
    embedding = affinities @ eigenvectors_sample @ np.diag(eigenvalues_inv)
    
    return embedding


def analyze_eigenspectrum(
    eigenvalues: np.ndarray,
    plot: bool = False
) -> dict:
    """
    Analyze the eigenspectrum for diagnostic purposes.
    
    Provides insights into manifold structure:
    - Sharp eigengaps indicate natural clustering
    - Slow decay suggests high-dimensional structure
    - Fast decay indicates low intrinsic dimension
    
    Args:
        eigenvalues: Array of eigenvalues
        plot: If True, create visualization (requires matplotlib)
    
    Returns:
        Dictionary with analysis results:
        - 'spectral_gap': Gap between first and second eigenvalue
        - 'eigengap_ratios': Ratios between consecutive eigenvalues
        - 'estimated_dim': Estimated intrinsic dimension
        - 'decay_rate': Rate of eigenvalue decay
    """
    # Skip zero eigenvalue
    eigenvalues = eigenvalues[eigenvalues > 1e-10]
    
    results = {}
    
    if len(eigenvalues) < 2:
        results['spectral_gap'] = 0
        results['estimated_dim'] = 1
        return results
    
    # Spectral gap (indicates clustering)
    results['spectral_gap'] = eigenvalues[0]
    
    # Eigengap ratios
    results['eigengap_ratios'] = eigenvalues[1:] / eigenvalues[:-1]
    
    # Estimated dimension
    results['estimated_dim'] = estimate_intrinsic_dimension(eigenvalues)
    
    # Decay rate (fit exponential)
    log_eig = np.log(eigenvalues + 1e-10)
    x = np.arange(len(eigenvalues))
    slope, _ = np.polyfit(x, log_eig, 1)
    results['decay_rate'] = -slope
    
    if plot:
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            
            axes[0].semilogy(eigenvalues, 'o-')
            axes[0].set_xlabel('Index')
            axes[0].set_ylabel('Eigenvalue')
            axes[0].set_title('Eigenspectrum')
            
            axes[1].plot(results['eigengap_ratios'], 'o-')
            axes[1].set_xlabel('Index')
            axes[1].set_ylabel('Eigengap Ratio (λ_{k+1}/λ_k)')
            axes[1].set_title('Eigengap Analysis')
            
            plt.tight_layout()
            plt.show()
            
        except ImportError:
            warnings.warn("matplotlib not available for plotting")
    
    return results
