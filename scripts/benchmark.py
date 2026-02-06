#!/usr/bin/env python
"""
RMCD Benchmark Script

Evaluate RMCD on standard change detection datasets.

Usage:
    python scripts/benchmark.py --dataset levir_cd --data_root /path/to/data
"""

import argparse
import json
import time
import numpy as np
from pathlib import Path
from tqdm import tqdm
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from rmcd import RMCDDetector, load_config
from rmcd.datasets import LEVIRCDDataset, WHUCDDataset, S2LookingDataset, SYSUCDDataset
from rmcd.utils.metrics import compute_all_metrics, print_metrics, aggregate_metrics


DATASETS = {
    'levir_cd': (LEVIRCDDataset, 'configs/levir_cd.yaml'),
    'whu_cd': (WHUCDDataset, 'configs/whu_cd.yaml'),
    's2looking': (S2LookingDataset, 'configs/s2looking.yaml'),
    'sysu_cd': (SYSUCDDataset, 'configs/sysu_cd.yaml'),
}


def main():
    parser = argparse.ArgumentParser(description='RMCD Benchmark')
    parser.add_argument('--dataset', required=True, choices=DATASETS.keys())
    parser.add_argument('--data_root', required=True, help='Dataset root directory')
    parser.add_argument('--split', default='test', help='Dataset split')
    parser.add_argument('--config', default=None, help='Override config path')
    parser.add_argument('--output_dir', default='results', help='Output directory')
    parser.add_argument('--save_maps', action='store_true', help='Save change maps')
    parser.add_argument('--max_samples', type=int, default=None, help='Max samples')
    args = parser.parse_args()
    
    # Setup
    output_dir = Path(args.output_dir) / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load dataset
    DatasetClass, default_config = DATASETS[args.dataset]
    dataset = DatasetClass(args.data_root, split=args.split)
    print(f"Dataset: {args.dataset} ({len(dataset)} samples)")
    
    # Load config
    config_path = args.config or (Path(__file__).parent.parent / default_config)
    config = load_config(config_path) if Path(config_path).exists() else None
    detector = RMCDDetector(config)
    detector.config['experiment']['verbose'] = 0
    
    # Run evaluation
    all_metrics = []
    times = []
    
    n_samples = min(len(dataset), args.max_samples) if args.max_samples else len(dataset)
    
    for i in tqdm(range(n_samples), desc=f"Evaluating {args.dataset}"):
        sample = dataset[i]
        img1, img2, gt = sample['image1'], sample['image2'], sample['label']
        
        start = time.time()
        pred = detector.detect(img1, img2)
        elapsed = time.time() - start
        times.append(elapsed)
        
        metrics = compute_all_metrics(pred, gt)
        metrics['sample_id'] = sample['sample_id']
        metrics['time'] = elapsed
        all_metrics.append(metrics)
        
        if args.save_maps:
            from PIL import Image
            save_path = output_dir / f"{sample['sample_id']}_pred.png"
            Image.fromarray((pred * 255).astype(np.uint8)).save(save_path)
    
    # Aggregate results
    agg = aggregate_metrics(all_metrics)
    agg['mean_time'] = np.mean(times)
    agg['std_time'] = np.std(times)
    
    print_metrics(agg, f'{args.dataset.upper()} Results')
    print(f"Mean time per image: {agg['mean_time']:.2f}s ± {agg['std_time']:.2f}s")
    
    # Save results
    results_path = output_dir / 'results.json'
    with open(results_path, 'w') as f:
        serializable = {k: float(v) if isinstance(v, (np.floating, float)) else v 
                       for k, v in agg.items()}
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved to: {results_path}")


if __name__ == '__main__':
    main()
