"""
3D Coordinate System Transformations

This module provides functions for transforming points between different
coordinate systems (world, camera) and working with homogeneous coordinates
and rotation matrices.

Extracted from Notebook 1: Understanding 3D Coordinate Systems
"""

import numpy as np
from typing import Union


def to_homogeneous_3d(points: np.ndarray) -> np.ndarray:
    """
    Convert 3D Euclidean coordinates to homogeneous coordinates.

    Args:
        points: Array of shape (N, 3) or (3,) containing 3D points

    Returns:
        Array of shape (N, 4) or (4,) with homogeneous coordinates

    Examples:
        >>> point = np.array([1, 2, 3])
        >>> to_homogeneous_3d(point)
        array([1, 2, 3, 1])

        >>> points = np.array([[1, 2, 3], [4, 5, 6]])
        >>> to_homogeneous_3d(points)
        array([[1, 2, 3, 1],
               [4, 5, 6, 1]])
    """
    if points.ndim == 1:
        # Single point: shape (3,) -> (4,)
        return np.append(points, 1)
    else:
        # Multiple points: shape (N, 3) -> (N, 4)
        N = points.shape[0]
        ones = np.ones((N, 1))
        return np.hstack([points, ones])


def from_homogeneous_3d(points_h: np.ndarray) -> np.ndarray:
    """
    Convert homogeneous coordinates to 3D Euclidean coordinates.

    Args:
        points_h: Array of shape (N, 4) or (4,) with homogeneous coordinates

    Returns:
        Array of shape (N, 3) or (3,) with Euclidean coordinates

    Examples:
        >>> point_h = np.array([2, 4, 6, 2])
        >>> from_homogeneous_3d(point_h)
        array([1., 2., 3.])
    """
    if points_h.ndim == 1:
        # Single point: shape (4,) -> (3,)
        return points_h[:3] / points_h[3]
    else:
        # Multiple points: shape (N, 4) -> (N, 3)
        return points_h[:, :3] / points_h[:, 3:4]


def rotation_matrix_x(theta: float) -> np.ndarray:
    """
    Create rotation matrix for rotation around X-axis.

    Args:
        theta: Rotation angle in radians

    Returns:
        3x3 rotation matrix

    Notes:
        Positive angles rotate counter-clockwise when looking down
        the axis toward the origin (right-hand rule).
    """
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([
        [1,  0,  0],
        [0,  c, -s],
        [0,  s,  c]
    ])


def rotation_matrix_y(theta: float) -> np.ndarray:
    """
    Create rotation matrix for rotation around Y-axis.

    Args:
        theta: Rotation angle in radians

    Returns:
        3x3 rotation matrix

    Notes:
        Positive angles rotate counter-clockwise when looking down
        the axis toward the origin (right-hand rule).
    """
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([
        [ c,  0,  s],
        [ 0,  1,  0],
        [-s,  0,  c]
    ])


def rotation_matrix_z(theta: float) -> np.ndarray:
    """
    Create rotation matrix for rotation around Z-axis.

    Args:
        theta: Rotation angle in radians

    Returns:
        3x3 rotation matrix

    Notes:
        Positive angles rotate counter-clockwise when looking down
        the axis toward the origin (right-hand rule).
    """
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([
        [c, -s,  0],
        [s,  c,  0],
        [0,  0,  1]
    ])


def euler_to_rotation_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """
    Convert Euler angles to rotation matrix (ZYX convention).

    Args:
        roll: Rotation around X-axis (radians)
        pitch: Rotation around Y-axis (radians)
        yaw: Rotation around Z-axis (radians)

    Returns:
        3x3 rotation matrix R = R_z(yaw) @ R_y(pitch) @ R_x(roll)

    Notes:
        Uses ZYX (yaw-pitch-roll) convention, standard in robotics and aviation.
        Order of application: first roll, then pitch, then yaw.

    Examples:
        >>> roll, pitch, yaw = np.deg2rad(30), np.deg2rad(45), np.deg2rad(60)
        >>> R = euler_to_rotation_matrix(roll, pitch, yaw)
        >>> np.linalg.det(R)  # Should be 1.0
        1.0
    """
    R_x = rotation_matrix_x(roll)
    R_y = rotation_matrix_y(pitch)
    R_z = rotation_matrix_z(yaw)

    # Combine: first roll, then pitch, then yaw
    return R_z @ R_y @ R_x


def world_to_camera(points_world: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    Transform points from world coordinates to camera coordinates.

    Args:
        points_world: Array of shape (N, 3) or (3,) - points in world coords
        R: 3x3 rotation matrix
        t: 3x1 or (3,) translation vector

    Returns:
        Array of shape (N, 3) or (3,) - points in camera coords

    Formula:
        p_camera = R @ p_world + t

    Notes:
        - R: rotation matrix (camera orientation in world frame)
        - t: translation vector = -R @ camera_center
        - The translation vector t is NOT the camera position

    Examples:
        >>> points = np.array([[1, 2, 3], [4, 5, 6]])
        >>> R = np.eye(3)
        >>> t = np.array([1, 1, 1])
        >>> world_to_camera(points, R, t)
        array([[2, 3, 4],
               [5, 6, 7]])
    """
    # Ensure t is a 1D array
    t = np.asarray(t).flatten()

    if points_world.ndim == 1:
        # Single point
        return R @ points_world + t
    else:
        # Multiple points: (N, 3)
        # Apply: p_cam = R @ p_world + t for each point
        return (R @ points_world.T).T + t


def camera_to_world(points_camera: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    Transform points from camera coordinates back to world coordinates.

    Args:
        points_camera: Array of shape (N, 3) or (3,) - points in camera coords
        R: 3x3 rotation matrix
        t: 3x1 or (3,) translation vector

    Returns:
        Array of shape (N, 3) or (3,) - points in world coords

    Formula:
        p_world = R^T @ (p_camera - t)

    Notes:
        R^T = R^{-1} for rotation matrices (orthogonal property)
        This is the inverse transformation of world_to_camera.

    Examples:
        >>> # Round-trip test
        >>> points_world = np.array([[1, 2, 3]])
        >>> R = np.eye(3)
        >>> t = np.array([1, 1, 1])
        >>> points_cam = world_to_camera(points_world, R, t)
        >>> points_recovered = camera_to_world(points_cam, R, t)
        >>> np.allclose(points_world, points_recovered)
        True
    """
    # Ensure t is a 1D array
    t = np.asarray(t).flatten()

    if points_camera.ndim == 1:
        # Single point
        return R.T @ (points_camera - t)
    else:
        # Multiple points: (N, 3)
        return (R.T @ (points_camera - t).T).T


def verify_rotation_matrix(R: np.ndarray, tol: float = 1e-6) -> bool:
    """
    Verify that a matrix is a valid rotation matrix.

    A valid rotation matrix must satisfy:
    1. R^T @ R = I (orthogonal)
    2. det(R) = 1 (preserves orientation)

    Args:
        R: 3x3 matrix to check
        tol: Tolerance for numerical errors

    Returns:
        True if R is a valid rotation matrix, False otherwise

    Examples:
        >>> R = np.eye(3)
        >>> verify_rotation_matrix(R)
        True

        >>> R = euler_to_rotation_matrix(0.1, 0.2, 0.3)
        >>> verify_rotation_matrix(R)
        True
    """
    if R.shape != (3, 3):
        return False

    # Check orthogonality: R^T @ R = I
    identity = R.T @ R
    is_orthogonal = np.allclose(identity, np.eye(3), atol=tol)

    # Check determinant = 1
    det = np.linalg.det(R)
    det_is_one = np.isclose(det, 1.0, atol=tol)

    return is_orthogonal and det_is_one
