"""
Pytest configuration and shared fixtures for all tests.

This module provides fixtures that are used across multiple test files:
- Sample cameras
- Sample rotation matrices
- Sample 3D points and pixels
- Helper assertions
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path so we can import src as a package
sys.path.insert(0, str(Path(__file__).parent.parent))

# Now import from src package
import src.camera_model as camera_model
import src.coordinate_systems as coordinate_systems
import src.calibration as calibration

PinholeCamera = camera_model.PinholeCamera
rotation_matrix_x = coordinate_systems.rotation_matrix_x
rotation_matrix_y = coordinate_systems.rotation_matrix_y
rotation_matrix_z = coordinate_systems.rotation_matrix_z
euler_to_rotation_matrix = coordinate_systems.euler_to_rotation_matrix
get_kitti_intrinsics = calibration.get_kitti_intrinsics


# ==================== Camera Fixtures ====================

@pytest.fixture
def sample_camera():
    """
    Basic 640x480 webcam-like camera.

    Returns:
        PinholeCamera with typical webcam parameters
    """
    return PinholeCamera(
        focal_length=(500, 500),
        principal_point=(320, 240),
        image_size=(640, 480)
    )


@pytest.fixture
def kitti_camera():
    """
    KITTI dataset camera (left color, cam2).

    Returns:
        PinholeCamera with KITTI parameters
    """
    K = get_kitti_intrinsics()
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    return PinholeCamera(
        focal_length=(fx, fy),
        principal_point=(cx, cy),
        image_size=(1242, 375)
    )


# ==================== Rotation Matrix Fixtures ====================

@pytest.fixture
def sample_rotation_matrices():
    """
    Collection of test rotation matrices.

    Returns:
        Dictionary with various rotation matrices:
        - identity: No rotation
        - rot_x_45: 45° around X-axis
        - rot_y_90: 90° around Y-axis
        - rot_z_180: 180° around Z-axis
        - euler_30_45_60: Combined Euler angles
    """
    return {
        'identity': np.eye(3),
        'rot_x_45': rotation_matrix_x(np.deg2rad(45)),
        'rot_y_90': rotation_matrix_y(np.deg2rad(90)),
        'rot_z_180': rotation_matrix_z(np.deg2rad(180)),
        'euler_30_45_60': euler_to_rotation_matrix(
            np.deg2rad(30),
            np.deg2rad(45),
            np.deg2rad(60)
        )
    }


# ==================== 3D Point Fixtures ====================

@pytest.fixture
def sample_3d_points():
    """
    Collection of test 3D points.

    Returns:
        Dictionary with various point sets:
        - origin: [0, 0, 0]
        - unit_axes: Points along X, Y, Z axes
        - cube_vertices: 8 vertices of unit cube
        - random_points: 10 random points in [-10, 10]^3
    """
    return {
        'origin': np.array([0, 0, 0]),
        'unit_axes': np.array([
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1]
        ]),
        'cube_vertices': np.array([
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]
        ]),
        'random_points': np.random.RandomState(42).randn(10, 3) * 10
    }


@pytest.fixture
def cube_vertices():
    """
    8 vertices of a unit cube centered at origin.

    Returns:
        Array of shape (8, 3)
    """
    return np.array([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]
    ])


# ==================== 2D Pixel Fixtures ====================

@pytest.fixture
def sample_pixels():
    """
    Collection of test pixel coordinates.

    Returns:
        Dictionary with various pixel locations for 640x480 image:
        - center: Image center
        - corners: 4 image corners
        - grid: 3x3 grid of pixels
    """
    return {
        'center': np.array([320, 240]),
        'corners': np.array([
            [0, 0],
            [640, 0],
            [640, 480],
            [0, 480]
        ]),
        'grid': np.array([
            [160, 120], [320, 120], [480, 120],
            [160, 240], [320, 240], [480, 240],
            [160, 360], [320, 360], [480, 360]
        ])
    }


# ==================== Helper Assertions ====================

def assert_rotation_matrix_valid(R: np.ndarray, tol: float = 1e-10):
    """
    Assert that R is a valid rotation matrix.

    A valid rotation matrix must satisfy:
    1. R^T @ R = I (orthogonal)
    2. det(R) = 1 (preserves orientation)

    Args:
        R: 3x3 matrix to check
        tol: Tolerance for numerical errors

    Raises:
        AssertionError: If R is not a valid rotation matrix
    """
    assert R.shape == (3, 3), f"Expected shape (3, 3), got {R.shape}"

    # Check orthogonality
    identity = R.T @ R
    assert np.allclose(identity, np.eye(3), atol=tol), \
        "R^T @ R is not identity (not orthogonal)"

    # Check determinant
    det = np.linalg.det(R)
    assert np.isclose(det, 1.0, atol=tol), \
        f"det(R) = {det}, expected 1.0"


def assert_arrays_close(a: np.ndarray, b: np.ndarray, tol: float = 1e-10):
    """
    Assert that two arrays are element-wise close.

    Args:
        a: First array (or array-like)
        b: Second array (or array-like)
        tol: Tolerance for numerical errors

    Raises:
        AssertionError: If arrays are not close
    """
    # Convert to arrays if needed
    a = np.asarray(a)
    b = np.asarray(b)

    assert a.shape == b.shape, f"Shape mismatch: {a.shape} vs {b.shape}"
    assert np.allclose(a, b, atol=tol), \
        f"Arrays not close. Max diff: {np.max(np.abs(a - b))}"


# ==================== Temporary Directory Fixture ====================

@pytest.fixture
def temp_data_dir(tmp_path):
    """
    Create temporary directory for I/O tests.

    Args:
        tmp_path: pytest's built-in temporary directory fixture

    Returns:
        Path to temporary directory
    """
    data_dir = tmp_path / "test_data"
    data_dir.mkdir()
    return data_dir


# ==================== Export helpers for use in tests ====================

__all__ = [
    'sample_camera',
    'kitti_camera',
    'sample_rotation_matrices',
    'sample_3d_points',
    'cube_vertices',
    'sample_pixels',
    'assert_rotation_matrix_valid',
    'assert_arrays_close',
    'temp_data_dir',
]
