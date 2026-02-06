"""
Configuration Management Module

Handles loading, merging, and validating YAML configuration files.
"""

import yaml
from pathlib import Path
from typing import Dict, Optional, Union
from copy import deepcopy


def load_config(path: Union[str, Path]) -> Dict:
    """
    Load configuration from YAML file.
    
    Supports inheritance via '_base_' key that references parent config.
    
    Args:
        path: Path to YAML configuration file
    
    Returns:
        Configuration dictionary
    
    Example:
        >>> config = load_config('configs/levir_cd.yaml')
        >>> print(config['spectral']['num_eigenvectors'])
    """
    path = Path(path)
    
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    
    with open(path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    if config is None:
        config = {}
    
    # Handle inheritance
    if '_base_' in config:
        base_path = path.parent / config['_base_']
        base_config = load_config(base_path)
        del config['_base_']
        config = merge_configs(base_config, config)
    
    return config


def merge_configs(base: Dict, override: Dict) -> Dict:
    """
    Recursively merge two configuration dictionaries.
    
    Override values take precedence over base values.
    
    Args:
        base: Base configuration
        override: Override configuration
    
    Returns:
        Merged configuration
    """
    merged = deepcopy(base)
    
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    
    return merged


def save_config(config: Dict, path: Union[str, Path]):
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        path: Output path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(config, f, default_flow_style=False, sort_keys=False)


def validate_config(config: Dict, schema: Optional[Dict] = None) -> bool:
    """
    Validate configuration against expected schema.
    
    Args:
        config: Configuration to validate
        schema: Optional schema dictionary
    
    Returns:
        True if valid
    
    Raises:
        ValueError: If configuration is invalid
    """
    required_sections = ['manifold', 'graph', 'spectral', 'alignment', 'detection']
    
    for section in required_sections:
        if section not in config:
            raise ValueError(f"Missing required config section: {section}")
    
    # Validate numeric ranges
    if config['graph']['k_neighbors'] < 1:
        raise ValueError("k_neighbors must be >= 1")
    
    if config['spectral']['num_eigenvectors'] < 2:
        raise ValueError("num_eigenvectors must be >= 2")
    
    if config['spectral']['diffusion_time'] <= 0:
        raise ValueError("diffusion_time must be > 0")
    
    return True


def config_to_args(config: Dict) -> Dict:
    """
    Flatten nested config to flat argument dictionary.
    
    Useful for passing config to functions that expect flat kwargs.
    
    Args:
        config: Nested configuration
    
    Returns:
        Flattened dictionary
    """
    args = {}
    
    for section, params in config.items():
        if isinstance(params, dict):
            args.update(params)
        else:
            args[section] = params
    
    return args
