"""
Tests for coordinate_systems module.

Tests cover:
- Homogeneous coordinate conversions
- Rotation matrices
- Coordinate transformations
"""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.coordinate_systems import (
    to_homogeneous_3d, from_homogeneous_3d,
    rotation_matrix_x, rotation_matrix_y, rotation_matrix_z,
    euler_to_rotation_matrix, world_to_camera, camera_to_world,
    verify_rotation_matrix
)
from conftest import assert_rotation_matrix_valid, assert_arrays_close


class TestHomogeneousCoordinates:
    """Tests for homogeneous coordinate conversions."""

    def test_to_homogeneous_single_point(self):
        """Test converting single point to homogeneous."""
        point = np.array([1, 2, 3])
        point_h = to_homogeneous_3d(point)

        assert point_h.shape == (4,)
        assert np.allclose(point_h, [1, 2, 3, 1])

    def test_to_homogeneous_multiple_points(self):
        """Test converting multiple points to homogeneous."""
        points = np.array([[1, 2, 3], [4, 5, 6]])
        points_h = to_homogeneous_3d(points)

        assert points_h.shape == (2, 4)
        assert np.allclose(points_h[:, 3], [1, 1])

    def test_from_homogeneous_single_point(self):
        """Test converting single point from homogeneous."""
        point_h = np.array([2, 4, 6, 2])
        point = from_homogeneous_3d(point_h)

        assert point.shape == (3,)
        assert np.allclose(point, [1, 2, 3])

    def test_from_homogeneous_multiple_points(self):
        """Test converting multiple points from homogeneous."""
        points_h = np.array([[2, 4, 6, 2], [3, 6, 9, 3]])
        points = from_homogeneous_3d(points_h)

        assert points.shape == (2, 3)
        assert np.allclose(points[0], [1, 2, 3])
        assert np.allclose(points[1], [1, 2, 3])

    def test_round_trip_conversion(self):
        """Test to/from homogeneous is identity."""
        original = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        recovered = from_homogeneous_3d(to_homogeneous_3d(original))

        assert_arrays_close(original, recovered)

    def test_scale_invariance(self):
        """Test homogeneous coords are scale invariant."""
        point_h1 = np.array([2, 4, 6, 2])
        point_h2 = np.array([1, 2, 3, 1])

        point1 = from_homogeneous_3d(point_h1)
        point2 = from_homogeneous_3d(point_h2)

        assert_arrays_close(point1, point2)


class TestRotationMatrices:
    """Tests for rotation matrix functions."""

    def test_rotation_x_properties(self):
        """Test X-rotation has correct properties."""
        R = rotation_matrix_x(np.deg2rad(45))
        assert_rotation_matrix_valid(R)

    def test_rotation_y_properties(self):
        """Test Y-rotation has correct properties."""
        R = rotation_matrix_y(np.deg2rad(45))
        assert_rotation_matrix_valid(R)

    def test_rotation_z_properties(self):
        """Test Z-rotation has correct properties."""
        R = rotation_matrix_z(np.deg2rad(45))
        assert_rotation_matrix_valid(R)

    def test_rotation_angles(self):
        """Test specific rotation angles."""
        # 0 degrees = identity
        assert_arrays_close(rotation_matrix_x(0), np.eye(3))
        assert_arrays_close(rotation_matrix_y(0), np.eye(3))
        assert_arrays_close(rotation_matrix_z(0), np.eye(3))

        # 360 degrees = identity
        assert_arrays_close(rotation_matrix_x(2*np.pi), np.eye(3), tol=1e-9)
        assert_arrays_close(rotation_matrix_y(2*np.pi), np.eye(3), tol=1e-9)
        assert_arrays_close(rotation_matrix_z(2*np.pi), np.eye(3), tol=1e-9)

    def test_euler_to_rotation(self):
        """Test Euler angle conversion."""
        R = euler_to_rotation_matrix(
            np.deg2rad(30),
            np.deg2rad(45),
            np.deg2rad(60)
        )
        assert_rotation_matrix_valid(R)

    def test_rotation_order_matters(self):
        """Test that rotation order matters."""
        Rx = rotation_matrix_x(np.deg2rad(30))
        Ry = rotation_matrix_y(np.deg2rad(45))

        # Rx @ Ry != Ry @ Rx (in general)
        R1 = Rx @ Ry
        R2 = Ry @ Rx

        # Should NOT be equal
        assert not np.allclose(R1, R2)

    def test_identity_rotation(self):
        """Test zero Euler angles give identity."""
        R = euler_to_rotation_matrix(0, 0, 0)
        assert_arrays_close(R, np.eye(3))

    def test_rotation_inverse(self):
        """Test R.T @ R = I."""
        R = euler_to_rotation_matrix(0.1, 0.2, 0.3)
        identity = R.T @ R
        assert_arrays_close(identity, np.eye(3))

    def test_rotation_preserves_length(self):
        """Test rotation preserves vector length."""
        R = rotation_matrix_z(np.deg2rad(45))
        v = np.array([3, 4, 0])
        v_rotated = R @ v

        assert np.isclose(np.linalg.norm(v), np.linalg.norm(v_rotated))

    def test_verify_rotation_matrix_valid(self):
        """Test verify_rotation_matrix with valid matrix."""
        R = rotation_matrix_x(np.deg2rad(30))
        assert verify_rotation_matrix(R)

    def test_verify_rotation_matrix_invalid(self):
        """Test verify_rotation_matrix with invalid matrix."""
        # Not orthogonal
        R_bad = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]])
        assert not verify_rotation_matrix(R_bad)

        # Wrong determinant
        R_reflection = np.diag([1, 1, -1])  # det = -1
        assert not verify_rotation_matrix(R_reflection)


class TestCoordinateTransformations:
    """Tests for world-camera transformations."""

    def test_world_to_camera_identity(self):
        """Test transformation with identity R and zero t."""
        points = np.array([[1, 2, 3], [4, 5, 6]])
        R = np.eye(3)
        t = np.zeros(3)

        points_cam = world_to_camera(points, R, t)
        assert_arrays_close(points, points_cam)

    def test_world_to_camera_translation(self):
        """Test transformation with only translation."""
        points = np.array([[1, 2, 3], [4, 5, 6]])
        R = np.eye(3)
        t = np.array([1, 1, 1])

        points_cam = world_to_camera(points, R, t)
        expected = points + t
        assert_arrays_close(points_cam, expected)

    def test_world_to_camera_rotation(self):
        """Test transformation with only rotation."""
        points = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        R = rotation_matrix_z(np.deg2rad(90))
        t = np.zeros(3)

        points_cam = world_to_camera(points, R, t)

        # After 90° Z-rotation: [1,0,0] -> [0,1,0], [0,1,0] -> [-1,0,0]
        assert np.isclose(points_cam[0, 1], 1, atol=1e-10)
        assert np.isclose(points_cam[1, 0], -1, atol=1e-10)

    def test_world_to_camera_combined(self):
        """Test transformation with rotation and translation."""
        point = np.array([1, 2, 3])
        R = rotation_matrix_x(np.deg2rad(45))
        t = np.array([1, 0, 0])

        point_cam = world_to_camera(point, R, t)

        # Should apply R @ p + t
        expected = R @ point + t
        assert_arrays_close(point_cam, expected)

    def test_camera_to_world(self):
        """Test inverse transformation."""
        point_world = np.array([5, 3, 8])
        R = rotation_matrix_y(np.deg2rad(30))
        t = np.array([1, 2, 3])

        # Forward
        point_cam = world_to_camera(point_world, R, t)

        # Backward
        point_recovered = camera_to_world(point_cam, R, t)

        assert_arrays_close(point_world, point_recovered)

    def test_round_trip_transform(self):
        """Test world->camera->world is identity."""
        points_world = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        R = euler_to_rotation_matrix(0.1, 0.2, 0.3)
        t = np.array([1, 2, 3])

        points_cam = world_to_camera(points_world, R, t)
        points_recovered = camera_to_world(points_cam, R, t)

        assert_arrays_close(points_world, points_recovered)

    def test_vectorized_transform(self):
        """Test transformation works with multiple points."""
        points = np.random.randn(100, 3)
        R = rotation_matrix_z(np.deg2rad(45))
        t = np.array([1, 2, 3])

        points_cam = world_to_camera(points, R, t)

        assert points_cam.shape == (100, 3)

    def test_camera_center_location(self):
        """Test camera center is at -R.T @ t in world coords."""
        R = rotation_matrix_y(np.deg2rad(45))
        t = np.array([1, 2, 3])

        camera_center = -R.T @ t

        # Transform camera center to camera coords, should be origin
        center_in_cam = world_to_camera(camera_center, R, t)

        assert_arrays_close(center_in_cam, np.zeros(3))
