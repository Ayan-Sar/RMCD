# RMCD: Riemannian Manifold Change Detection

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A **training-free** method for multi-temporal remote sensing change detection using **Riemannian manifold geometry** and **diffusion maps**.

> **IEEE Geoscience and Remote Sensing Letters**  
> *Training-Free Riemannian Manifold Geodesic Change Detection for Remote Sensing Imagery*

## 🌟 Highlights

- **Training-Free**: No labeled data, neural networks, or pre-training required
- **Radiometrically Invariant**: Robust to illumination and seasonal changes
- **Interpretable**: Based on well-defined geometric principles
- **Competitive Performance**: Achieves F1 scores of 81-89% across benchmark datasets

## 📊 Performance

| Dataset | F1-Score | IoU | Overall Accuracy |
|---------|----------|-----|------------------|
| LEVIR-CD | 89.47% | 80.98% | 98.76% |
| WHU-CD | 86.34% | 75.97% | 98.21% |
| S2Looking | 81.56% | 68.84% | 94.37% |
| SYSU-CD | 84.23% | 72.69% | 95.84% |

## 🔧 Installation

```bash
# Clone repository
git clone https://github.com/rmcd-authors/rmcd.git
cd rmcd

# Install dependencies
pip install -r requirements.txt

# Install package
pip install -e .
```

## 🚀 Quick Start

### Python API

```python
from rmcd import RMCDDetector
import numpy as np
from PIL import Image

# Load bitemporal images
img1 = np.array(Image.open('image_t1.png'))
img2 = np.array(Image.open('image_t2.png'))

# Create detector and run
detector = RMCDDetector()
change_map = detector.detect(img1, img2)

# Save result
Image.fromarray((change_map * 255).astype(np.uint8)).save('change_map.png')
```

### Command Line

```bash
# Single image pair
python scripts/run_demo.py --img1 path/to/t1.png --img2 path/to/t2.png

# Benchmark evaluation
python scripts/benchmark.py --dataset levir_cd --data_root /path/to/data
```

## 📁 Project Structure

```
rmcd/
├── configs/              # Configuration files
│   ├── default.yaml      # Default parameters
│   ├── levir_cd.yaml     # LEVIR-CD optimized
│   ├── whu_cd.yaml       # WHU-CD optimized
│   ├── s2looking.yaml    # S2Looking optimized
│   └── sysu_cd.yaml      # SYSU-CD optimized
├── rmcd/
│   ├── core/             # Core algorithms
│   │   ├── manifold.py   # Riemannian metric construction
│   │   ├── laplacian.py  # Graph Laplacian computation
│   │   ├── spectral.py   # Eigendecomposition & diffusion maps
│   │   ├── alignment.py  # Tangent space alignment
│   │   ├── distance.py   # Geodesic distance computation
│   │   └── detector.py   # Main RMCDDetector class
│   ├── datasets/         # Dataset loaders
│   └── utils/            # Utilities (metrics, visualization, etc.)
├── scripts/              # Experiment scripts
└── tests/                # Unit tests
```

## ⚙️ Configuration

Key parameters in `configs/default.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `spectral.num_eigenvectors` | 30 | Embedding dimensionality |
| `spectral.diffusion_time` | 3.0 | Diffusion scale parameter |
| `graph.k_neighbors` | 16 | k-NN graph connectivity |
| `graph.spatial_bandwidth` | 5.0 | Spatial kernel bandwidth |
| `graph.spectral_bandwidth` | 0.5 | Spectral kernel bandwidth |
| `alignment.tangent_dim` | 10 | Tangent space dimension |
| `detection.threshold_method` | 'otsu' | Thresholding method |

## 📖 Method Overview

RMCD models bitemporal images as points on Riemannian manifolds and detects changes by computing geodesic distances:

1. **Manifold Construction**: Build local Riemannian metric from image gradients
2. **Graph Laplacian**: Construct k-NN graph with spatial-spectral kernel
3. **Spectral Embedding**: Eigendecompose Laplacian for diffusion coordinates
4. **Tangent Alignment**: Align embeddings via Procrustes analysis
5. **Distance Computation**: Compute diffusion distance as change measure
6. **Thresholding**: Apply Otsu's method for binary change map

## 📄 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- LEVIR-CD, WHU-CD, S2Looking, SYSU-CD dataset authors
- Diffusion maps theory: Coifman & Lafon (2006)
