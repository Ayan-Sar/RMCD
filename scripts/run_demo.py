#!/usr/bin/env python
"""
RMCD Demo Script

Demonstrates change detection on a single image pair.

Usage:
    python scripts/run_demo.py --img1 path/to/t1.png --img2 path/to/t2.png
    python scripts/run_demo.py --img1 t1.png --img2 t2.png --config configs/levir_cd.yaml
"""

import argparse
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from rmcd import RMCDDetector, load_config
from rmcd.utils.visualization import create_change_overlay, create_comparison_figure


def load_image(path: str) -> np.ndarray:
    """Load image from path."""
    try:
        from PIL import Image
        return np.array(Image.open(path))
    except ImportError:
        import cv2
        return cv2.imread(path)[:, :, ::-1]


def main():
    parser = argparse.ArgumentParser(description='RMCD Change Detection Demo')
    parser.add_argument('--img1', required=True, help='Path to first image (time 1)')
    parser.add_argument('--img2', required=True, help='Path to second image (time 2)')
    parser.add_argument('--config', default=None, help='Path to config YAML')
    parser.add_argument('--output', default='change_map.png', help='Output path')
    parser.add_argument('--gt', default=None, help='Optional ground truth for evaluation')
    parser.add_argument('--verbose', type=int, default=1, help='Verbosity level (0-2)')
    args = parser.parse_args()
    
    # Load images
    print(f"Loading images...")
    img1 = load_image(args.img1)
    img2 = load_image(args.img2)
    print(f"  Image 1: {img1.shape}")
    print(f"  Image 2: {img2.shape}")
    
    # Initialize detector
    config = load_config(args.config) if args.config else None
    detector = RMCDDetector(config)
    detector.config['experiment']['verbose'] = args.verbose
    
    # Run detection
    print("\nRunning RMCD change detection...")
    change_map, distance_map = detector.detect(img1, img2, return_distance=True)
    
    # Save results
    from PIL import Image
    Image.fromarray((change_map * 255).astype(np.uint8)).save(args.output)
    print(f"\nChange map saved to: {args.output}")
    
    # Evaluate if ground truth provided
    if args.gt:
        from rmcd.utils.metrics import compute_all_metrics, print_metrics
        gt = load_image(args.gt)
        if gt.ndim == 3:
            gt = gt[:, :, 0]
        gt = (gt > 127).astype(np.uint8)
        
        metrics = compute_all_metrics(change_map, gt)
        print_metrics(metrics, 'RMCD Results')
    
    # Create visualization
    overlay_path = args.output.replace('.png', '_overlay.png')
    overlay = create_change_overlay(img2, change_map)
    Image.fromarray(overlay).save(overlay_path)
    print(f"Overlay saved to: {overlay_path}")
    
    print("\nDone!")


if __name__ == '__main__':
    main()
