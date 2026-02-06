"""
Unit tests for RMCD core modules.
"""

import numpy as np
import pytest
from scipy.sparse import csr_matrix


class TestManifold:
    """Tests for manifold.py module."""
    
    def test_compute_gradient_grayscale(self):
        """Test gradient computation on grayscale image."""
        from rmcd.core.manifold import compute_gradient
        
        img = np.random.rand(64, 64)
        grad = compute_gradient(img)
        
        assert grad.shape == (64, 64, 2)
        assert not np.any(np.isnan(grad))
    
    def test_compute_gradient_rgb(self):
        """Test gradient computation on RGB image."""
        from rmcd.core.manifold import compute_gradient
        
        img = np.random.rand(64, 64, 3)
        grad = compute_gradient(img)
        
        assert grad.shape == (64, 64, 2, 3)
    
    def test_compute_riemannian_metric(self):
        """Test metric tensor construction."""
        from rmcd.core.manifold import compute_gradient, compute_riemannian_metric
        
        img = np.random.rand(32, 32)
        grad = compute_gradient(img)
        metric = compute_riemannian_metric(grad, sigma_g=20.0, alpha=0.5)
        
        assert metric.shape == (32, 32, 2, 2)
        # Check positive definiteness (trace > 0)
        traces = metric[:, :, 0, 0] + metric[:, :, 1, 1]
        assert np.all(traces > 0)


class TestLaplacian:
    """Tests for laplacian.py module."""
    
    def test_compute_affinity_matrix(self):
        """Test affinity matrix construction."""
        from rmcd.core.laplacian import compute_affinity_matrix_fast
        
        img = np.random.rand(16, 16, 3)
        W = compute_affinity_matrix_fast(img, k_neighbors=8)
        
        assert W.shape == (256, 256)
        assert isinstance(W, csr_matrix)
        # Check symmetry
        assert np.allclose(W.toarray(), W.T.toarray())
    
    def test_compute_normalized_laplacian(self):
        """Test Laplacian computation."""
        from rmcd.core.laplacian import compute_affinity_matrix_fast, compute_normalized_laplacian
        
        img = np.random.rand(16, 16, 3)
        W = compute_affinity_matrix_fast(img, k_neighbors=8)
        L = compute_normalized_laplacian(W, 'symmetric')
        
        assert L.shape == W.shape
        # Check row sums approximately 0 for normalized Laplacian
        # Actually for symmetric normalized, row sums are not 0


class TestSpectral:
    """Tests for spectral.py module."""
    
    def test_compute_eigenpairs(self):
        """Test eigendecomposition."""
        from rmcd.core.laplacian import compute_affinity_matrix_fast, compute_normalized_laplacian
        from rmcd.core.spectral import compute_eigenpairs
        
        img = np.random.rand(16, 16, 3)
        W = compute_affinity_matrix_fast(img, k_neighbors=8)
        L = compute_normalized_laplacian(W)
        
        eigenvalues, eigenvectors = compute_eigenpairs(L, num_eigenvectors=10)
        
        assert len(eigenvalues) == 11  # +1 for trivial
        assert eigenvectors.shape == (256, 11)
        # Check smallest eigenvalue is near 0
        assert eigenvalues[0] < 0.01
    
    def test_compute_diffusion_coordinates(self):
        """Test diffusion coordinate computation."""
        from rmcd.core.spectral import compute_diffusion_coordinates
        
        eigenvalues = np.array([0, 0.1, 0.2, 0.5, 1.0])
        eigenvectors = np.random.rand(100, 5)
        
        coords = compute_diffusion_coordinates(eigenvalues, eigenvectors, diffusion_time=2.0)
        
        assert coords.shape == (100, 4)  # Skip first


class TestAlignment:
    """Tests for alignment.py module."""
    
    def test_orthogonal_procrustes_alignment(self):
        """Test Procrustes alignment."""
        from rmcd.core.alignment import orthogonal_procrustes_alignment
        
        basis1 = np.random.rand(10, 5)
        R_true = np.linalg.qr(np.random.rand(5, 5))[0]
        basis2 = basis1 @ R_true
        
        R_est, _ = orthogonal_procrustes_alignment(basis1, basis2)
        
        assert R_est.shape == (5, 5)
        # Check orthogonality
        assert np.allclose(R_est @ R_est.T, np.eye(5), atol=1e-5)


class TestDistance:
    """Tests for distance.py module."""
    
    def test_compute_diffusion_distance(self):
        """Test distance computation."""
        from rmcd.core.distance import compute_diffusion_distance
        
        coords1 = np.random.rand(100, 10)
        coords2 = coords1 + 0.1 * np.random.rand(100, 10)
        
        dist = compute_diffusion_distance(coords1, coords2)
        
        assert dist.shape == (100,)
        assert np.all(dist >= 0)


class TestDetector:
    """Tests for detector.py module."""
    
    def test_detector_initialization(self):
        """Test detector can be initialized."""
        from rmcd.core.detector import RMCDDetector
        
        detector = RMCDDetector()
        assert detector is not None
        assert 'manifold' in detector.config
    
    def test_detector_small_image(self):
        """Test detection on small synthetic image."""
        from rmcd.core.detector import RMCDDetector
        
        # Create synthetic images with known change
        img1 = np.random.rand(32, 32, 3) * 0.5
        img2 = img1.copy()
        img2[10:20, 10:20] = 0.8  # Add change region
        
        detector = RMCDDetector()
        detector.config['experiment']['verbose'] = 0
        
        change_map = detector.detect(img1, img2)
        
        assert change_map.shape == (32, 32)
        assert np.all(np.isin(change_map, [0, 1]))


class TestMetrics:
    """Tests for metrics.py module."""
    
    def test_compute_f1_score(self):
        """Test F1 score computation."""
        from rmcd.utils.metrics import compute_f1_score
        
        pred = np.array([1, 1, 0, 0, 1])
        gt = np.array([1, 0, 0, 1, 1])
        
        f1 = compute_f1_score(pred, gt)
        
        assert 0 <= f1 <= 1
    
    def test_compute_all_metrics(self):
        """Test all metrics computation."""
        from rmcd.utils.metrics import compute_all_metrics
        
        pred = np.random.randint(0, 2, (64, 64))
        gt = np.random.randint(0, 2, (64, 64))
        
        metrics = compute_all_metrics(pred, gt)
        
        assert 'f1' in metrics
        assert 'iou' in metrics
        assert 'oa' in metrics
        assert 'kappa' in metrics


class TestThreshold:
    """Tests for threshold.py module."""
    
    def test_otsu_threshold(self):
        """Test Otsu thresholding."""
        from rmcd.utils.threshold import otsu_threshold
        
        # Bimodal distribution
        values = np.concatenate([np.random.normal(0.2, 0.1, 500),
                                np.random.normal(0.8, 0.1, 500)])
        
        thresh = otsu_threshold(values.reshape(10, 100))
        
        assert 0.3 < thresh < 0.7


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
