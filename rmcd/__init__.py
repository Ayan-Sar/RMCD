"""
RMCD: Riemannian Manifold Change Detection

A training-free method for multi-temporal remote sensing change detection
using Riemannian manifold geometry and diffusion maps.

IEEE Transactions on Geoscience and Remote Sensing
"""

from rmcd.core.detector import RMCDDetector
from rmcd.utils.config import load_config

__version__ = "1.0.0"
__author__ = "RMCD Authors"
__license__ = "MIT"

__all__ = [
    "RMCDDetector",
    "load_config",
    "__version__",
]
