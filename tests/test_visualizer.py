"""
Tests for visualizer module.

Tests cover:
- Coordinate frame drawing
- Camera frustum visualization
- 3D scene plotting
- Projection pipeline visualization
- Ray casting visualization
- Helper functions
"""

import pytest
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.visualizer import (
    draw_coordinate_frame, draw_camera_frustum, plot_projection_pipeline,
    plot_3d_scene, plot_ray_casting, setup_3d_axes, add_image_boundary
)
from src.camera_model import PinholeCamera
from conftest import sample_camera


class TestCoordinateFrameDrawing:
    """Tests for coordinate frame drawing functions."""

    def test_draw_coordinate_frame_default(self):
        """Test drawing coordinate frame with default parameters."""
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        # Should not raise
        draw_coordinate_frame(ax)
        plt.close(fig)

    def test_draw_coordinate_frame_with_rotation(self):
        """Test drawing coordinate frame with rotation."""
        from src.coordinate_systems import rotation_matrix_z
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        R = rotation_matrix_z(np.deg2rad(45))

        # Should not raise
        draw_coordinate_frame(ax, origin=np.array([1, 2, 3]),
                             rotation=R, scale=2.0, label="Test")
        plt.close(fig)

    def test_draw_coordinate_frame_with_origin(self):
        """Test drawing coordinate frame at custom origin."""
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        # Should not raise
        draw_coordinate_frame(ax, origin=np.array([5, 5, 5]), scale=3.0)
        plt.close(fig)

    def test_draw_coordinate_frame_with_label(self):
        """Test drawing coordinate frame with label."""
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        # Should not raise
        draw_coordinate_frame(ax, label="World Frame")
        plt.close(fig)


class TestCameraFrustumVisualization:
    """Tests for camera frustum visualization."""

    def test_draw_camera_frustum_basic(self, sample_camera):
        """Test drawing basic camera frustum."""
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        # Should not raise
        draw_camera_frustum(ax, sample_camera, near=2.0, far=10.0)
        plt.close(fig)

    def test_draw_camera_frustum_custom_appearance(self, sample_camera):
        """Test drawing frustum with custom appearance."""
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        # Should not raise with custom colors/alpha
        draw_camera_frustum(ax, sample_camera, near=1.0, far=5.0,
                           color='red', alpha=0.5)
        plt.close(fig)

    def test_draw_camera_frustum_different_depths(self, sample_camera):
        """Test drawing frustum with different near/far values."""
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        # Test with very close near plane
        draw_camera_frustum(ax, sample_camera, near=0.1, far=20.0)
        plt.close(fig)


class TestPlottingFunctions:
    """Tests for main plotting functions."""

    def test_plot_projection_pipeline_creates_figure(self, sample_camera):
        """Test that plot_projection_pipeline creates a figure."""
        points = np.array([[1, 2, 5], [2, 3, 10]])

        # Should create figure without raising
        plot_projection_pipeline(points, sample_camera)
        plt.close('all')

    def test_plot_projection_pipeline_with_title(self, sample_camera):
        """Test projection pipeline with custom title."""
        points = np.array([[0, 0, 5], [1, 1, 8]])

        # Should handle custom title
        plot_projection_pipeline(points, sample_camera, title="Custom Title")
        plt.close('all')

    def test_plot_3d_scene_basic(self):
        """Test basic 3D scene plotting."""
        points = np.random.randn(20, 3) * 5

        # Should create plot without camera
        plot_3d_scene(points, title="Test Scene")
        plt.close('all')

    def test_plot_3d_scene_with_camera(self, sample_camera):
        """Test 3D scene with camera visualization."""
        points = np.random.randn(20, 3) * 5

        # Should handle camera parameter
        plot_3d_scene(points, camera=sample_camera, title="With Camera")
        plt.close('all')

    def test_plot_3d_scene_with_colors(self):
        """Test 3D scene with custom point colors."""
        points = np.random.randn(30, 3) * 5
        colors = np.random.rand(30)

        # Should handle custom colors
        plot_3d_scene(points, point_colors=colors, title="Colored Points")
        plt.close('all')

    def test_plot_ray_casting_basic(self, sample_camera):
        """Test basic ray casting visualization."""
        pixels = np.array([[320, 240], [400, 300]])
        depths = np.array([5.0, 8.0])

        # Should create dual-panel plot
        plot_ray_casting(pixels, sample_camera, depths)
        plt.close('all')

    def test_plot_ray_casting_multiple_rays(self, sample_camera):
        """Test ray casting with multiple rays."""
        pixels = np.array([[320, 240], [400, 300], [200, 180], [500, 350]])
        depths = np.array([5.0, 8.0, 3.0, 12.0])

        # Should handle multiple rays
        plot_ray_casting(pixels, sample_camera, depths, title="Multiple Rays")
        plt.close('all')


class TestHelperFunctions:
    """Tests for helper functions."""

    def test_setup_3d_axes_default(self):
        """Test setup_3d_axes with default parameters."""
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        setup_3d_axes(ax)

        assert ax.get_xlim() == (-10, 10)
        assert ax.get_ylim() == (-10, 10)
        assert ax.get_zlim() == (-10, 10)
        plt.close(fig)

    def test_setup_3d_axes_custom(self):
        """Test setup_3d_axes with custom limits."""
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        setup_3d_axes(ax, xlim=(-5, 5), ylim=(-3, 3), zlim=(0, 10))

        assert ax.get_xlim() == (-5, 5)
        assert ax.get_ylim() == (-3, 3)
        assert ax.get_zlim() == (0, 10)
        plt.close(fig)

    def test_setup_3d_axes_asymmetric(self):
        """Test setup_3d_axes with asymmetric limits."""
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        setup_3d_axes(ax, xlim=(-20, 5), ylim=(-1, 15), zlim=(-8, 2))

        assert ax.get_xlim() == (-20, 5)
        assert ax.get_ylim() == (-1, 15)
        assert ax.get_zlim() == (-8, 2)
        plt.close(fig)

    def test_add_image_boundary(self):
        """Test adding image boundary rectangle."""
        fig, ax = plt.subplots()

        add_image_boundary(ax, 640, 480)

        # Check that a rectangle patch was added
        patches = ax.patches
        assert len(patches) == 1
        plt.close(fig)

    def test_add_image_boundary_custom_size(self):
        """Test adding image boundary with custom size."""
        fig, ax = plt.subplots()

        add_image_boundary(ax, 1920, 1080)

        patches = ax.patches
        assert len(patches) == 1
        plt.close(fig)


# Note: create_interactive_rotation_demo() requires ipywidgets and Jupyter
# Cannot be easily tested in automated CI environment
@pytest.mark.skip(reason="Requires Jupyter environment with ipywidgets")
def test_create_interactive_rotation_demo():
    """Test interactive rotation demo (requires Jupyter)."""
    # Would need to mock ipywidgets.interact
    pass
