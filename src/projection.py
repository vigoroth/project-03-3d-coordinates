"""
Projection Mathematics and Utilities

This module provides functions for the complete projection pipeline:
- Building intrinsic matrices
- Perspective projection (3D camera → 2D normalized)
- Applying intrinsics (normalized → pixels)
- Backprojection (pixels + depth → 3D)
- Utility functions for handling edge cases

Extracted from Notebook 2 (cells 10, 20-21) and Notebook 3 (cell 12)
"""

import numpy as np
from typing import Tuple, Optional


def build_intrinsic_matrix(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """
    Build the camera intrinsic matrix K.

    Args:
        fx: Focal length in X direction (pixels)
        fy: Focal length in Y direction (pixels)
        cx: Principal point X coordinate (pixels)
        cy: Principal point Y coordinate (pixels)

    Returns:
        3x3 intrinsic matrix K

    Examples:
        >>> K = build_intrinsic_matrix(500, 500, 320, 240)
        >>> K
        array([[500,   0, 320],
               [  0, 500, 240],
               [  0,   0,   1]])
    """
    return np.array([
        [fx,  0, cx],
        [ 0, fy, cy],
        [ 0,  0,  1]
    ])


def perspective_projection(points_camera: np.ndarray) -> np.ndarray:
    """
    Perform perspective division: (X_c, Y_c, Z_c) → (x, y).

    Args:
        points_camera: Array of shape (N, 3) or (3,) - points in camera coords

    Returns:
        Array of shape (N, 2) or (2,) - normalized image coordinates

    Formula:
        x = X_c / Z_c
        y = Y_c / Z_c

    Notes:
        This is the core perspective projection step that divides by depth.
        Points with Z_c <= 0 (behind camera) will produce invalid results.

    Examples:
        >>> points = np.array([[1, 2, 5], [2, 4, 10]])
        >>> perspective_projection(points)
        array([[0.2, 0.4],
               [0.2, 0.4]])
    """
    if points_camera.ndim == 1:
        # Single point
        X_c, Y_c, Z_c = points_camera
        return np.array([X_c / Z_c, Y_c / Z_c])
    else:
        # Multiple points
        return points_camera[:, :2] / points_camera[:, 2:3]


def perspective_divide(points_camera: np.ndarray) -> np.ndarray:
    """
    Alternative name for perspective_projection.

    Common terminology in computer vision.
    """
    return perspective_projection(points_camera)


def apply_intrinsics(normalized_points: np.ndarray, K: np.ndarray) -> np.ndarray:
    """
    Apply intrinsic matrix to convert normalized coords to pixels.

    Args:
        normalized_points: Array of shape (N, 2) or (2,) - normalized image coords
        K: 3x3 intrinsic matrix

    Returns:
        Array of shape (N, 2) or (2,) - pixel coordinates

    Formula:
        u = fx * x + cx
        v = fy * y + cy

    Examples:
        >>> K = build_intrinsic_matrix(500, 500, 320, 240)
        >>> normalized = np.array([[0.2, 0.4]])
        >>> apply_intrinsics(normalized, K)
        array([[420., 440.]])
    """
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    if normalized_points.ndim == 1:
        # Single point
        x, y = normalized_points
        u = fx * x + cx
        v = fy * y + cy
        return np.array([u, v])
    else:
        # Multiple points
        x = normalized_points[:, 0]
        y = normalized_points[:, 1]
        u = fx * x + cx
        v = fy * y + cy
        return np.column_stack([u, v])


def backproject_point(pixel: np.ndarray, depth: float,
                     fx: float, fy: float, cx: float, cy: float,
                     R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    Backproject a 2D pixel with known depth to 3D world point.

    Args:
        pixel: Array of shape (2,) - pixel coordinates (u, v)
        depth: Depth value Z_c in camera coordinates
        fx: Focal length in X direction
        fy: Focal length in Y direction
        cx: Principal point X coordinate
        cy: Principal point Y coordinate
        R: 3x3 rotation matrix (world → camera)
        t: 3x1 or (3,) translation vector

    Returns:
        Array of shape (3,) - 3D point in world coordinates

    Formula:
        1. Pixel → Normalized: x = (u - cx) / fx, y = (v - cy) / fy
        2. Normalized → Camera 3D: (x*depth, y*depth, depth)
        3. Camera → World: p_world = R^T @ (p_camera - t)

    Examples:
        >>> pixel = np.array([400, 300])
        >>> depth = 5.0
        >>> R = np.eye(3)
        >>> t = np.zeros(3)
        >>> backproject_point(pixel, depth, 500, 500, 320, 240, R, t)
        array([0.8, 0.6, 5. ])
    """
    # Ensure t is 1D array
    t = np.asarray(t).flatten()

    # Step 1: Pixel → Normalized coords
    x = (pixel[0] - cx) / fx
    y = (pixel[1] - cy) / fy

    # Step 2: Normalized → 3D in camera coords using depth
    point_camera = np.array([x * depth, y * depth, depth])

    # Step 3: Camera → World
    point_world = R.T @ (point_camera - t)

    return point_world


def project_points_full_pipeline(points_world: np.ndarray,
                                 K: np.ndarray,
                                 R: np.ndarray,
                                 t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Complete projection pipeline without camera object.

    Args:
        points_world: Array of shape (N, 3) - points in world coords
        K: 3x3 intrinsic matrix
        R: 3x3 rotation matrix
        t: 3x1 or (3,) translation vector

    Returns:
        pixels: Array of shape (N, 2) - pixel coordinates
        depths: Array of shape (N,) - depth values Z_c

    Notes:
        This is a convenience function that combines world_to_camera,
        perspective_projection, and apply_intrinsics.
    """
    from .coordinate_systems import world_to_camera

    # Ensure t is 1D
    t = np.asarray(t).flatten()

    # World → Camera
    points_camera = world_to_camera(points_world, R, t)

    # Perspective projection
    normalized = perspective_projection(points_camera)

    # Apply intrinsics
    pixels = apply_intrinsics(normalized, K)

    # Extract depths
    depths = points_camera[:, 2]

    return pixels, depths


def check_points_behind_camera(points_camera: np.ndarray,
                               min_depth: float = 0.01) -> np.ndarray:
    """
    Check which points are in front of the camera.

    Args:
        points_camera: Array of shape (N, 3) - points in camera coords
        min_depth: Minimum valid depth (default: 0.01)

    Returns:
        Boolean array of shape (N,) - True if point is in front

    Notes:
        Points with Z_c <= min_depth are considered invalid:
        - Z_c <= 0: Behind camera or at camera center
        - 0 < Z_c <= min_depth: Too close, numerical issues

    Examples:
        >>> points = np.array([[1, 1, 5], [1, 1, -1], [1, 1, 0]])
        >>> check_points_behind_camera(points)
        array([ True, False, False])
    """
    if points_camera.ndim == 1:
        # Single point
        return points_camera[2] > min_depth
    else:
        # Multiple points
        return points_camera[:, 2] > min_depth


def filter_valid_projections(pixels: np.ndarray,
                             depths: np.ndarray,
                             image_width: int,
                             image_height: int,
                             min_depth: float = 0.01) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Filter out invalid projections (behind camera or outside image).

    Args:
        pixels: Array of shape (N, 2) - pixel coordinates
        depths: Array of shape (N,) - depth values
        image_width: Image width in pixels
        image_height: Image height in pixels
        min_depth: Minimum valid depth

    Returns:
        valid_pixels: Filtered pixel coordinates
        valid_depths: Filtered depth values
        valid_mask: Boolean mask indicating valid points

    Notes:
        A point is valid if:
        1. Depth > min_depth (in front of camera)
        2. 0 <= u < image_width (within horizontal bounds)
        3. 0 <= v < image_height (within vertical bounds)

    Examples:
        >>> pixels = np.array([[100, 100], [700, 500], [300, 200]])
        >>> depths = np.array([5, 10, -1])
        >>> valid_px, valid_d, mask = filter_valid_projections(
        ...     pixels, depths, 640, 480, 0.01)
        >>> mask
        array([ True, False, False])
    """
    # Check depth
    depth_valid = depths > min_depth

    # Check image bounds
    u_valid = (pixels[:, 0] >= 0) & (pixels[:, 0] < image_width)
    v_valid = (pixels[:, 1] >= 0) & (pixels[:, 1] < image_height)

    # Combine all conditions
    valid_mask = depth_valid & u_valid & v_valid

    valid_pixels = pixels[valid_mask]
    valid_depths = depths[valid_mask]

    return valid_pixels, valid_depths, valid_mask


def compute_ray_direction(pixel: np.ndarray,
                          fx: float, fy: float,
                          cx: float, cy: float,
                          R: np.ndarray) -> np.ndarray:
    """
    Compute the 3D ray direction in world coordinates for a pixel.

    Args:
        pixel: Array of shape (2,) - pixel coordinates (u, v)
        fx: Focal length in X direction
        fy: Focal length in Y direction
        cx: Principal point X coordinate
        cy: Principal point Y coordinate
        R: 3x3 rotation matrix (world → camera)

    Returns:
        Array of shape (3,) - unit ray direction in world coordinates

    Notes:
        The ray equation is: P(λ) = camera_center + λ * ray_direction
        where λ >= 0 is the distance parameter.

    Examples:
        >>> pixel = np.array([320, 240])
        >>> R = np.eye(3)
        >>> ray_dir = compute_ray_direction(pixel, 500, 500, 320, 240, R)
        >>> ray_dir
        array([0., 0., 1.])
    """
    # Pixel → Normalized
    x = (pixel[0] - cx) / fx
    y = (pixel[1] - cy) / fy

    # Ray direction in camera coords (unnormalized)
    d_cam = np.array([x, y, 1])

    # Normalize
    d_cam = d_cam / np.linalg.norm(d_cam)

    # Transform to world coords
    d_world = R.T @ d_cam

    return d_world
