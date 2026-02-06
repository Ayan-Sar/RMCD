"""
Preprocessing Module

Implements image preprocessing operations including normalization,
co-registration, and patch extraction for large images.
"""

import numpy as np
from typing import Tuple, Optional, List, Union
import warnings


def normalize_image(
    image: np.ndarray,
    method: str = 'zscore',
    per_band: bool = True
) -> np.ndarray:
    """
    Normalize image intensities.
    
    Args:
        image: Input image (H, W) or (H, W, B)
        method: Normalization method:
               'zscore' = (x - mean) / std (default)
               'minmax' = scale to [0, 1]
               'meanstd' = subtract mean only
               'percentile' = robust scaling using 1st and 99th percentile
        per_band: If True, normalize each band independently
    
    Returns:
        Normalized image with same shape
    """
    image = image.astype(np.float64)
    
    if image.ndim == 2:
        image = image[:, :, np.newaxis]
        was_2d = True
    else:
        was_2d = False
    
    H, W, B = image.shape
    
    for b in range(B) if per_band else range(1):
        if per_band:
            data = image[:, :, b]
        else:
            data = image
        
        if method == 'zscore':
            mean = np.mean(data)
            std = np.std(data)
            if std > 1e-10:
                normalized = (data - mean) / std
            else:
                normalized = data - mean
                
        elif method == 'minmax':
            min_val = np.min(data)
            max_val = np.max(data)
            if max_val > min_val:
                normalized = (data - min_val) / (max_val - min_val)
            else:
                normalized = np.zeros_like(data)
                
        elif method == 'meanstd':
            normalized = data - np.mean(data)
            
        elif method == 'percentile':
            p1 = np.percentile(data, 1)
            p99 = np.percentile(data, 99)
            if p99 > p1:
                normalized = (data - p1) / (p99 - p1)
                normalized = np.clip(normalized, 0, 1)
            else:
                normalized = np.zeros_like(data)
                
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        if per_band:
            image[:, :, b] = normalized
        else:
            image = normalized
    
    if was_2d:
        image = image[:, :, 0]
    
    return image


def coregister_images(
    image1: np.ndarray,
    image2: np.ndarray,
    method: str = 'sift',
    max_features: int = 1000
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Co-register two images using feature-based matching.
    
    Aligns image2 to image1 using detected keypoints and
    estimated transformation.
    
    Args:
        image1: Reference image (H, W) or (H, W, B)
        image2: Image to warp (H, W) or (H, W, B)
        method: Feature detection method ('sift' or 'orb')
        max_features: Maximum number of features to detect
    
    Returns:
        Tuple of:
        - image1: Original reference image (unchanged)
        - image2_warped: Warped image2 aligned to image1
        - info: Dictionary with registration information
    
    Note:
        Requires OpenCV. Falls back to returning original images
        if registration fails.
    """
    try:
        import cv2
    except ImportError:
        warnings.warn("OpenCV not available. Returning original images.")
        return image1, image2, {'success': False, 'error': 'OpenCV not installed'}
    
    # Convert to grayscale for feature detection
    if image1.ndim == 3:
        gray1 = cv2.cvtColor(
            (image1 * 255).astype(np.uint8) if image1.max() <= 1 else image1.astype(np.uint8),
            cv2.COLOR_RGB2GRAY
        )
        gray2 = cv2.cvtColor(
            (image2 * 255).astype(np.uint8) if image2.max() <= 1 else image2.astype(np.uint8),
            cv2.COLOR_RGB2GRAY
        )
    else:
        gray1 = (image1 * 255).astype(np.uint8) if image1.max() <= 1 else image1.astype(np.uint8)
        gray2 = (image2 * 255).astype(np.uint8) if image2.max() <= 1 else image2.astype(np.uint8)
    
    # Detect features
    if method == 'sift':
        detector = cv2.SIFT_create(nfeatures=max_features)
    elif method == 'orb':
        detector = cv2.ORB_create(nfeatures=max_features)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    kp1, desc1 = detector.detectAndCompute(gray1, None)
    kp2, desc2 = detector.detectAndCompute(gray2, None)
    
    if desc1 is None or desc2 is None or len(kp1) < 4 or len(kp2) < 4:
        warnings.warn("Not enough features detected. Returning original images.")
        return image1, image2, {'success': False, 'error': 'Not enough features'}
    
    # Match features
    if method == 'sift':
        matcher = cv2.BFMatcher(cv2.NORM_L2)
    else:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    
    matches = matcher.knnMatch(desc2, desc1, k=2)
    
    # Filter matches using Lowe's ratio test
    good_matches = []
    for m_n in matches:
        if len(m_n) == 2:
            m, n = m_n
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)
    
    if len(good_matches) < 4:
        warnings.warn("Not enough good matches. Returning original images.")
        return image1, image2, {'success': False, 'error': 'Not enough matches'}
    
    # Extract matched points
    pts2 = np.float32([kp2[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    pts1 = np.float32([kp1[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    
    # Estimate transformation
    M, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
    
    if M is None:
        warnings.warn("Homography estimation failed. Returning original images.")
        return image1, image2, {'success': False, 'error': 'Homography failed'}
    
    # Warp image2
    H, W = gray1.shape
    if image2.ndim == 3:
        image2_warped = cv2.warpPerspective(image2, M, (W, H))
    else:
        image2_warped = cv2.warpPerspective(image2, M, (W, H))
    
    # Registration info
    inliers = np.sum(mask) if mask is not None else 0
    info = {
        'success': True,
        'n_matches': len(good_matches),
        'n_inliers': inliers,
        'homography': M
    }
    
    return image1, image2_warped, info


def extract_patches(
    image: np.ndarray,
    patch_size: int = 512,
    stride: int = 256,
    pad_mode: str = 'reflect'
) -> Tuple[List[np.ndarray], List[Tuple[int, int]], Tuple[int, int]]:
    """
    Extract overlapping patches from large image.
    
    For processing large images that don't fit in memory, extract
    overlapping patches, process each, then merge.
    
    Args:
        image: Input image (H, W) or (H, W, B)
        patch_size: Size of each patch (square)
        stride: Step between patches (< patch_size for overlap)
        pad_mode: Padding mode for edge patches
    
    Returns:
        Tuple of:
        - patches: List of patch arrays
        - positions: List of (row, col) positions for each patch
        - original_shape: Original (H, W) for merging
    """
    if image.ndim == 2:
        image = image[:, :, np.newaxis]
    
    H, W, B = image.shape
    original_shape = (H, W)
    
    # Pad image if necessary
    pad_h = (patch_size - H % patch_size) % patch_size
    pad_w = (patch_size - W % patch_size) % patch_size
    
    if pad_h > 0 or pad_w > 0:
        if B == 1:
            image = np.pad(image[:, :, 0], ((0, pad_h), (0, pad_w)), mode=pad_mode)
            image = image[:, :, np.newaxis]
        else:
            image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode=pad_mode)
    
    H_pad, W_pad = image.shape[:2]
    
    patches = []
    positions = []
    
    for i in range(0, H_pad - patch_size + 1, stride):
        for j in range(0, W_pad - patch_size + 1, stride):
            patch = image[i:i+patch_size, j:j+patch_size]
            patches.append(patch)
            positions.append((i, j))
    
    return patches, positions, original_shape


def merge_patches(
    patches: List[np.ndarray],
    positions: List[Tuple[int, int]],
    original_shape: Tuple[int, int],
    patch_size: int = 512,
    merge_method: str = 'average'
) -> np.ndarray:
    """
    Merge overlapping patches back into full image.
    
    Args:
        patches: List of patch arrays (H, W) or (H, W, C)
        positions: List of (row, col) positions
        original_shape: Original (H, W) to crop to
        patch_size: Size of each patch
        merge_method: How to combine overlapping regions:
                     'average' = average overlapping pixels
                     'max' = take maximum
                     'last' = use last patch (no blending)
    
    Returns:
        Merged image of original_shape
    """
    H, W = original_shape
    
    # Determine output shape
    if patches[0].ndim == 3:
        C = patches[0].shape[2]
        merged = np.zeros((H + patch_size, W + patch_size, C), dtype=np.float64)
        counts = np.zeros((H + patch_size, W + patch_size, C), dtype=np.float64)
    else:
        merged = np.zeros((H + patch_size, W + patch_size), dtype=np.float64)
        counts = np.zeros((H + patch_size, W + patch_size), dtype=np.float64)
    
    for patch, (i, j) in zip(patches, positions):
        if merge_method == 'average':
            merged[i:i+patch_size, j:j+patch_size] += patch
            counts[i:i+patch_size, j:j+patch_size] += 1
        elif merge_method == 'max':
            merged[i:i+patch_size, j:j+patch_size] = np.maximum(
                merged[i:i+patch_size, j:j+patch_size], patch
            )
            counts[i:i+patch_size, j:j+patch_size] = 1
        elif merge_method == 'last':
            merged[i:i+patch_size, j:j+patch_size] = patch
            counts[i:i+patch_size, j:j+patch_size] = 1
    
    # Average overlapping regions
    if merge_method == 'average':
        counts = np.maximum(counts, 1)  # Avoid division by zero
        merged = merged / counts
    
    # Crop to original size
    merged = merged[:H, :W]
    
    return merged


def resize_image(
    image: np.ndarray,
    target_size: Tuple[int, int],
    method: str = 'bilinear'
) -> np.ndarray:
    """
    Resize image to target size.
    
    Args:
        image: Input image (H, W) or (H, W, B)
        target_size: Target (height, width)
        method: Interpolation method ('bilinear', 'nearest', 'cubic')
    
    Returns:
        Resized image
    """
    try:
        import cv2
        
        interpolation = {
            'nearest': cv2.INTER_NEAREST,
            'bilinear': cv2.INTER_LINEAR,
            'cubic': cv2.INTER_CUBIC
        }.get(method, cv2.INTER_LINEAR)
        
        return cv2.resize(image, (target_size[1], target_size[0]), interpolation=interpolation)
        
    except ImportError:
        from scipy.ndimage import zoom
        
        H, W = image.shape[:2]
        factors = (target_size[0] / H, target_size[1] / W)
        
        if image.ndim == 3:
            factors = factors + (1,)
        
        order = {'nearest': 0, 'bilinear': 1, 'cubic': 3}.get(method, 1)
        return zoom(image, factors, order=order)
