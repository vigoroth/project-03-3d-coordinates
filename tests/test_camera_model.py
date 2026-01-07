"""
Tests for camera_model module.

Tests cover:
- Camera initialization
- Projection methods
- Backprojection methods
- look_at() functionality
- Camera geometry
"""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.camera_model import PinholeCamera
from conftest import assert_arrays_close, assert_rotation_matrix_valid


class TestCameraInitialization:
    """Tests for camera initialization."""

    def test_default_initialization(self):
        """Test camera with default extrinsics."""
        camera = PinholeCamera(
            focal_length=(500, 500),
            principal_point=(320, 240),
            image_size=(640, 480)
        )

        assert camera.fx == 500
        assert camera.fy == 500
        assert camera.cx == 320
        assert camera.cy == 240
        assert camera.image_size == (640, 480)
        assert_arrays_close(camera.R, np.eye(3))
        assert_arrays_close(camera.t, np.zeros(3))

    def test_custom_extrinsics(self):
        """Test camera with custom R and t."""
        R = np.eye(3)
        t = np.array([1, 2, 3])

        camera = PinholeCamera(
            focal_length=(600, 600),
            principal_point=(400, 300),
            image_size=(800, 600),
            R=R,
            t=t
        )

        assert_arrays_close(camera.R, R)
        assert_arrays_close(camera.t, t)

    def test_intrinsic_matrix_correct(self):
        """Test K matrix is correctly built."""
        camera = PinholeCamera(
            focal_length=(500, 500),
            principal_point=(320, 240),
            image_size=(640, 480)
        )

        K = camera.K
        assert K[0, 0] == 500
        assert K[1, 1] == 500
        assert K[0, 2] == 320
        assert K[1, 2] == 240

    def test_image_size_storage(self):
        """Test image size is stored correctly."""
        camera = PinholeCamera(
            focal_length=(500, 500),
            principal_point=(320, 240),
            image_size=(1280, 720)
        )

        assert camera.image_size == (1280, 720)


class TestProjectionMethods:
    """Tests for projection methods."""

    def test_project_single_point(self, sample_camera):
        """Test projecting single 3D point."""
        point = np.array([[1, 2, 5]])
        pixels = sample_camera.project_points(point)

        assert pixels.shape == (1, 2)

    def test_project_multiple_points(self, sample_camera):
        """Test projecting multiple 3D points."""
        points = np.array([[1, 2, 5], [2, 3, 10], [0, 0, 8]])
        pixels = sample_camera.project_points(points)

        assert pixels.shape == (3, 2)

    def test_project_with_depth_return(self, sample_camera):
        """Test projection with depth return."""
        points = np.array([[1, 2, 5], [2, 3, 10]])
        pixels, depths = sample_camera.project_points(points, return_depth=True)

        assert pixels.shape == (2, 2)
        assert depths.shape == (2,)
        # Depths should be positive
        assert np.all(depths > 0)

    def test_points_behind_camera(self):
        """Test projection handles points behind camera."""
        camera = PinholeCamera(
            focal_length=(500, 500),
            principal_point=(320, 240),
            image_size=(640, 480)
        )

        points = np.array([[1, 1, 5], [1, 1, -1]])  # One in front, one behind
        pixels, depths = camera.project_points(points, return_depth=True)

        # Both get projected (division by negative Z)
        assert len(pixels) == 2
        assert depths[0] > 0
        assert depths[1] < 0  # Behind camera

    def test_projection_accuracy(self, sample_camera):
        """Test projection numerical accuracy."""
        # Project a point we can verify
        point = np.array([[0, 0, 10]])  # On optical axis, depth 10

        pixels = sample_camera.project_points(point)

        # Should project to principal point
        assert_arrays_close(pixels[0], [sample_camera.cx, sample_camera.cy])


class TestLookAtMethod:
    """Tests for look_at camera positioning."""

    def test_look_at_origin(self):
        """Test camera looking at origin."""
        camera = PinholeCamera(
            focal_length=(500, 500),
            principal_point=(320, 240),
            image_size=(640, 480)
        )

        camera.look_at(
            camera_pos=np.array([5, 0, 0]),
            target=np.array([0, 0, 0])
        )

        # Camera center should be at camera_pos
        center = camera.get_camera_center()
        assert_arrays_close(center, [5, 0, 0])

    def test_look_at_custom_target(self):
        """Test camera looking at custom target."""
        camera = PinholeCamera(
            focal_length=(500, 500),
            principal_point=(320, 240),
            image_size=(640, 480)
        )

        camera_pos = np.array([10, 5, -10])
        target = np.array([0, 0, 0])

        camera.look_at(camera_pos, target)

        center = camera.get_camera_center()
        assert_arrays_close(center, camera_pos)

    def test_look_at_camera_center(self):
        """Test camera center after look_at."""
        camera = PinholeCamera(
            focal_length=(500, 500),
            principal_point=(320, 240),
            image_size=(640, 480)
        )

        camera_pos = np.array([3, 4, 5])
        camera.look_at(camera_pos, np.array([0, 0, 0]))

        center = camera.get_camera_center()
        assert_arrays_close(center, camera_pos)

    def test_look_at_rotation_valid(self):
        """Test look_at produces valid rotation matrix."""
        camera = PinholeCamera(
            focal_length=(500, 500),
            principal_point=(320, 240),
            image_size=(640, 480)
        )

        camera.look_at(
            camera_pos=np.array([5, 3, -5]),
            target=np.array([0, 0, 0])
        )

        assert_rotation_matrix_valid(camera.R)


class TestBackprojectionMethods:
    """Tests for backprojection methods."""

    def test_backproject_with_camera(self, sample_camera):
        """Test backprojection using camera method."""
        pixel = np.array([400, 300])
        depth = 5.0

        point_3d = sample_camera.backproject_point(pixel, depth)

        assert point_3d.shape == (3,)
        # Depth should be preserved (approximately, in camera coords)

    def test_backproject_round_trip(self, sample_camera):
        """Test project then backproject recovers point."""
        original_point = np.array([[2, 3, 8]])

        # Project
        pixels, depths = sample_camera.project_points(original_point, return_depth=True)

        # Backproject
        recovered = sample_camera.backproject_point(pixels[0], depths[0])

        assert_arrays_close(original_point[0], recovered)

    def test_backproject_grid(self, sample_camera):
        """Test backprojecting grid of pixels."""
        pixels = np.array([
            [320, 240],  # Center
            [420, 340],  # Offset
            [220, 140]   # Another offset
        ])
        depth = 10.0

        points_3d = np.array([sample_camera.backproject_point(px, depth) for px in pixels])

        assert points_3d.shape == (3, 3)


class TestCameraGeometry:
    """Tests for camera geometric properties."""

    def test_get_camera_center(self, sample_camera):
        """Test getting camera center."""
        center = sample_camera.get_camera_center()

        assert center.shape == (3,)
        # Default camera at origin
        assert_arrays_close(center, np.zeros(3))

    def test_is_in_front(self, sample_camera):
        """Test checking if points are in front."""
        points = np.array([
            [0, 0, 5],    # In front
            [0, 0, -1],   # Behind
            [1, 2, 10]    # In front
        ])

        in_front = sample_camera.is_in_front(points)

        assert in_front[0] == True
        assert in_front[1] == False
        assert in_front[2] == True

    def test_projection_matrix(self, sample_camera):
        """Test getting projection matrix P = K @ [R|t]."""
        P = sample_camera.get_projection_matrix()

        assert P.shape == (3, 4)

    def test_set_extrinsics(self, sample_camera):
        """Test setting extrinsic parameters."""
        R = np.eye(3)
        t = np.array([1, 2, 3])

        sample_camera.set_extrinsics(R, t)

        assert_arrays_close(sample_camera.R, R)
        assert_arrays_close(sample_camera.t, t)

    def test_is_point_visible(self, sample_camera):
        """Test checking if pixel is visible."""
        # Within bounds
        assert sample_camera.is_point_visible(np.array([100, 100]))
        assert sample_camera.is_point_visible(np.array([320, 240]))

        # Outside bounds
        assert not sample_camera.is_point_visible(np.array([700, 500]))
        assert not sample_camera.is_point_visible(np.array([-10, 100]))

    def test_get_field_of_view(self, sample_camera):
        """Test computing field of view."""
        fov_h, fov_v = sample_camera.get_field_of_view()

        # Should be reasonable FOV values
        assert 0 < fov_h < 180
        assert 0 < fov_v < 180
        # Horizontal FOV should be larger (wider image)
        assert fov_h > fov_v

    def test_repr(self, sample_camera):
        """Test string representation."""
        repr_str = repr(sample_camera)

        assert 'PinholeCamera' in repr_str
        assert 'focal_length' in repr_str
