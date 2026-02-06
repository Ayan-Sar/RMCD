#!/usr/bin/env python
"""
RMCD Ablation Study Script

Analyze sensitivity to key parameters and component contributions.
"""

import argparse
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
from itertools import product
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from rmcd import RMCDDetector
from rmcd.datasets import LEVIRCDDataset
from rmcd.utils.metrics import compute_all_metrics, aggregate_metrics


def run_ablation(dataset, param_name, param_values, base_config, n_samples=50):
    """Run ablation for a single parameter."""
    results = []
    
    for value in tqdm(param_values, desc=f"Ablation: {param_name}"):
        detector = RMCDDetector(base_config)
        
        # Set parameter (handle nested configs)
        if '.' in param_name:
            section, key = param_name.split('.')
            detector.config[section][key] = value
        else:
            detector.config[param_name] = value
        
        detector.config['experiment']['verbose'] = 0
        
        metrics_list = []
        for i in range(min(n_samples, len(dataset))):
            sample = dataset[i]
            pred = detector.detect(sample['image1'], sample['image2'])
            metrics = compute_all_metrics(pred, sample['label'])
            metrics_list.append(metrics)
        
        agg = aggregate_metrics(metrics_list)
        agg['param_value'] = value
        results.append(agg)
    
    return results


def main():
    parser = argparse.ArgumentParser(description='RMCD Ablation Study')
    parser.add_argument('--data_root', required=True, help='Dataset root')
    parser.add_argument('--output_dir', default='results/ablation')
    parser.add_argument('--n_samples', type=int, default=50)
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    dataset = LEVIRCDDataset(args.data_root, split='test')
    print(f"Running ablation on {min(args.n_samples, len(dataset))} samples")
    
    # Parameter ranges to study
    ablations = {
        'spectral.num_eigenvectors': [10, 20, 30, 50, 100],
        'spectral.diffusion_time': [0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
        'graph.k_neighbors': [8, 12, 16, 24, 32],
        'alignment.tangent_dim': [5, 10, 15, 20],
    }
    
    all_results = {}
    
    for param_name, values in ablations.items():
        print(f"\n{'='*50}\nAblating: {param_name}\n{'='*50}")
        results = run_ablation(dataset, param_name, values, None, args.n_samples)
        all_results[param_name] = results
        
        print(f"\n{param_name}:")
        for r in results:
            print(f"  {r['param_value']:>6}: F1={r['f1']*100:.2f}%, IoU={r['iou']*100:.2f}%")
    
    # Save results
    save_path = output_dir / 'ablation_results.json'
    with open(save_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=float)
    print(f"\nResults saved to: {save_path}")


if __name__ == '__main__':
    main()
