"""
Tests for projection module.

Tests cover:
- Intrinsic matrix construction
- Perspective projection
- Backprojection
- Utility functions
"""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.projection import (
    build_intrinsic_matrix, perspective_projection, perspective_divide,
    apply_intrinsics, backproject_point, project_points_full_pipeline,
    check_points_behind_camera, filter_valid_projections, compute_ray_direction
)
from src.coordinate_systems import world_to_camera
from conftest import assert_arrays_close


class TestIntrinsicMatrix:
    """Tests for intrinsic matrix construction."""

    def test_build_intrinsic_matrix(self):
        """Test building K matrix."""
        K = build_intrinsic_matrix(500, 500, 320, 240)

        assert K.shape == (3, 3)
        assert K[0, 0] == 500  # fx
        assert K[1, 1] == 500  # fy
        assert K[0, 2] == 320  # cx
        assert K[1, 2] == 240  # cy
        assert K[2, 2] == 1

    def test_intrinsic_properties(self):
        """Test K is upper triangular."""
        K = build_intrinsic_matrix(600, 600, 400, 300)

        # Should be upper triangular
        assert K[1, 0] == 0
        assert K[2, 0] == 0
        assert K[2, 1] == 0

    def test_kitti_intrinsics(self):
        """Test KITTI intrinsic values."""
        fx, fy = 721.5377, 721.5377
        cx, cy = 609.5593, 172.8540

        K = build_intrinsic_matrix(fx, fy, cx, cy)

        assert np.isclose(K[0, 0], fx)
        assert np.isclose(K[1, 1], fy)
        assert np.isclose(K[0, 2], cx)
        assert np.isclose(K[1, 2], cy)


class TestPerspectiveProjection:
    """Tests for perspective projection."""

    def test_perspective_division_single_point(self):
        """Test perspective projection of single point."""
        point_cam = np.array([1, 2, 5])
        normalized = perspective_projection(point_cam)

        assert normalized.shape == (2,)
        assert np.isclose(normalized[0], 0.2)  # 1/5
        assert np.isclose(normalized[1], 0.4)  # 2/5

    def test_perspective_division_multiple_points(self):
        """Test perspective projection of multiple points."""
        points_cam = np.array([[1, 2, 5], [2, 4, 10]])
        normalized = perspective_projection(points_cam)

        assert normalized.shape == (2, 2)
        assert np.allclose(normalized[0], [0.2, 0.4])
        assert np.allclose(normalized[1], [0.2, 0.4])

    def test_depth_effect(self):
        """Test farther objects have smaller normalized coords."""
        # Same point at different depths
        point_near = np.array([2, 3, 5])
        point_far = np.array([2, 3, 10])

        norm_near = perspective_projection(point_near)
        norm_far = perspective_projection(point_far)

        # Farther point should have smaller normalized coords
        assert np.all(np.abs(norm_near) > np.abs(norm_far))

    def test_optical_axis_point(self):
        """Test point on optical axis projects to origin."""
        point = np.array([0, 0, 5])
        normalized = perspective_projection(point)

        assert_arrays_close(normalized, np.zeros(2))

    def test_points_at_same_depth(self):
        """Test multiple points at same depth."""
        points = np.array([
            [1, 2, 10],
            [2, 4, 10],
            [-1, -2, 10]
        ])
        normalized = perspective_projection(points)

        # All should have Z=10, so divide by 10
        expected = points[:, :2] / 10
        assert_arrays_close(normalized, expected)

    def test_perspective_divide_alias(self):
        """Test perspective_divide is alias for perspective_projection."""
        point = np.array([1, 2, 5])
        result1 = perspective_projection(point)
        result2 = perspective_divide(point)

        assert_arrays_close(result1, result2)


class TestApplyIntrinsics:
    """Tests for applying intrinsic matrix."""

    def test_apply_intrinsics_single_point(self):
        """Test applying K to single point."""
        K = build_intrinsic_matrix(500, 500, 320, 240)
        normalized = np.array([0.2, 0.4])

        pixels = apply_intrinsics(normalized, K)

        assert pixels.shape == (2,)
        assert np.isclose(pixels[0], 500 * 0.2 + 320)  # 420
        assert np.isclose(pixels[1], 500 * 0.4 + 240)  # 440

    def test_apply_intrinsics_multiple_points(self):
        """Test applying K to multiple points."""
        K = build_intrinsic_matrix(500, 500, 320, 240)
        normalized = np.array([[0, 0], [0.2, 0.4]])

        pixels = apply_intrinsics(normalized, K)

        assert pixels.shape == (2, 2)
        # Center point -> (cx, cy)
        assert_arrays_close(pixels[0], [320, 240])
        # Offset point
        assert_arrays_close(pixels[1], [420, 440])

    def test_center_pixel(self):
        """Test (0,0) normalized maps to principal point."""
        K = build_intrinsic_matrix(600, 600, 400, 300)
        normalized = np.array([0, 0])

        pixels = apply_intrinsics(normalized, K)

        assert_arrays_close(pixels, [400, 300])


class TestBackprojection:
    """Tests for backprojection."""

    def test_backproject_single_pixel(self):
        """Test backprojecting single pixel."""
        pixel = np.array([420, 440])
        depth = 5.0
        R = np.eye(3)
        t = np.zeros(3)

        point_3d = backproject_point(pixel, depth, 500, 500, 320, 240, R, t)

        assert point_3d.shape == (3,)
        # Should reverse the projection
        assert np.isclose(point_3d[2], depth)

    def test_backproject_center_pixel(self):
        """Test backprojecting center pixel gives optical axis."""
        pixel = np.array([320, 240])
        depth = 10.0
        R = np.eye(3)
        t = np.zeros(3)

        point_3d = backproject_point(pixel, depth, 500, 500, 320, 240, R, t)

        # Center pixel with identity transform should be [0, 0, depth]
        assert_arrays_close(point_3d, [0, 0, depth])

    def test_round_trip_projection(self):
        """Test project then backproject recovers point."""
        # Original 3D point
        point_world = np.array([2, 3, 8])
        R = np.eye(3)
        t = np.zeros(3)

        # Project
        K = build_intrinsic_matrix(500, 500, 320, 240)
        point_cam = world_to_camera(point_world, R, t)
        normalized = perspective_projection(point_cam)
        pixel = apply_intrinsics(normalized, K)
        depth = point_cam[2]

        # Backproject
        recovered = backproject_point(pixel, depth, 500, 500, 320, 240, R, t)

        assert_arrays_close(point_world, recovered)

    def test_backproject_with_rotation(self):
        """Test backprojection with rotated camera."""
        from src.coordinate_systems import rotation_matrix_y

        pixel = np.array([320, 240])
        depth = 5.0
        R = rotation_matrix_y(np.deg2rad(45))
        t = np.array([1, 2, 3])

        point_3d = backproject_point(pixel, depth, 500, 500, 320, 240, R, t)

        # Should be a valid 3D point
        assert point_3d.shape == (3,)


class TestFullPipeline:
    """Tests for complete projection pipeline."""

    def test_project_points_full_pipeline(self):
        """Test complete projection pipeline."""
        points_world = np.array([[1, 2, 5], [2, 3, 10]])
        K = build_intrinsic_matrix(500, 500, 320, 240)
        R = np.eye(3)
        t = np.zeros(3)

        pixels, depths = project_points_full_pipeline(points_world, K, R, t)

        assert pixels.shape == (2, 2)
        assert depths.shape == (2,)
        assert np.allclose(depths, [5, 10])

    def test_check_points_behind_camera(self):
        """Test checking points behind camera."""
        points = np.array([
            [1, 1, 5],    # In front
            [1, 1, -1],   # Behind
            [1, 1, 0.001] # Too close
        ])

        valid = check_points_behind_camera(points, min_depth=0.01)

        assert valid[0] == True
        assert valid[1] == False
        assert valid[2] == False

    def test_filter_valid_projections(self):
        """Test filtering invalid projections."""
        pixels = np.array([[100, 100], [700, 500], [300, 200]])
        depths = np.array([5, 10, -1])

        valid_px, valid_d, mask = filter_valid_projections(
            pixels, depths, 640, 480, 0.01
        )

        assert np.sum(mask) == 1  # Only first point valid
        assert len(valid_px) == 1
        assert_arrays_close(valid_px[0], [100, 100])

    def test_compute_ray_direction(self):
        """Test computing ray direction."""
        pixel = np.array([320, 240])  # Center
        R = np.eye(3)

        ray_dir = compute_ray_direction(pixel, 500, 500, 320, 240, R)

        assert ray_dir.shape == (3,)
        # Should be unit vector
        assert np.isclose(np.linalg.norm(ray_dir), 1.0)
        # Center pixel -> forward direction [0, 0, 1]
        assert_arrays_close(ray_dir, [0, 0, 1])
