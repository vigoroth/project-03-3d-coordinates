"""
3D Visualization Utilities

This module provides functions for visualizing:
- 3D coordinate frames
- Camera frustums
- Projection pipelines
- 3D scenes
- Ray casting

Extracted from Notebook 1 (cell 3) and Notebook 3 (cell 28)
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.patches import Rectangle
from typing import Optional, Tuple, List
import ipywidgets as widgets
from IPython.display import display


def draw_coordinate_frame(ax,
                          origin: np.ndarray = np.array([0, 0, 0]),
                          rotation: np.ndarray = np.eye(3),
                          scale: float = 1.0,
                          label: str = ""):
    """
    Draw a 3D coordinate frame (RGB axes: X=red, Y=green, Z=blue).

    Args:
        ax: Matplotlib 3D axis
        origin: 3D origin point (default: [0, 0, 0])
        rotation: 3x3 rotation matrix (default: identity)
        scale: Length of axes (default: 1.0)
        label: Label for the frame (default: "")

    Notes:
        - X-axis: Red
        - Y-axis: Green
        - Z-axis: Blue

    Examples:
        >>> fig = plt.figure()
        >>> ax = fig.add_subplot(111, projection='3d')
        >>> draw_coordinate_frame(ax, scale=2.0, label="World")
        >>> plt.show()
    """
    # Compute axes directions
    x_axis = rotation @ np.array([scale, 0, 0])
    y_axis = rotation @ np.array([0, scale, 0])
    z_axis = rotation @ np.array([0, 0, scale])

    # Draw axes using quiver (arrow)
    ax.quiver(origin[0], origin[1], origin[2],
             x_axis[0], x_axis[1], x_axis[2],
             color='r', arrow_length_ratio=0.15, linewidth=2.5, label='X' if not label else None)
    ax.quiver(origin[0], origin[1], origin[2],
             y_axis[0], y_axis[1], y_axis[2],
             color='g', arrow_length_ratio=0.15, linewidth=2.5, label='Y' if not label else None)
    ax.quiver(origin[0], origin[1], origin[2],
             z_axis[0], z_axis[1], z_axis[2],
             color='b', arrow_length_ratio=0.15, linewidth=2.5, label='Z' if not label else None)

    # Add text labels at endpoints
    if label:
        ax.text(origin[0], origin[1], origin[2], label,
               fontsize=10, weight='bold')


def draw_camera_frustum(ax,
                        camera,
                        near: float = 1.0,
                        far: float = 15.0,
                        color: str = 'blue',
                        alpha: float = 0.3):
    """
    Draw camera frustum in 3D plot.

    Args:
        ax: Matplotlib 3D axis
        camera: PinholeCamera instance
        near: Near plane distance (default: 1.0)
        far: Far plane distance (default: 15.0)
        color: Frustum color (default: 'blue')
        alpha: Transparency (default: 0.3)

    Notes:
        The frustum shows the visible volume of the camera from near to far.

    Examples:
        >>> from .camera_model import PinholeCamera
        >>> fig = plt.figure()
        >>> ax = fig.add_subplot(111, projection='3d')
        >>> camera = PinholeCamera((500, 500), (320, 240), (640, 480))
        >>> draw_camera_frustum(ax, camera, near=2, far=10)
        >>> plt.show()
    """
    # Image corners
    width, height = camera.image_size
    corners_2d = np.array([
        [0, 0],
        [width, 0],
        [width, height],
        [0, height]
    ])

    # Backproject at near and far depths
    near_points = np.array([camera.backproject_point(corner, near)
                           for corner in corners_2d])
    far_points = np.array([camera.backproject_point(corner, far)
                          for corner in corners_2d])

    camera_center = camera.get_camera_center()

    # Draw lines from camera to near plane
    for i in range(4):
        ax.plot([camera_center[0], near_points[i, 0]],
               [camera_center[1], near_points[i, 1]],
               [camera_center[2], near_points[i, 2]],
               color=color, linewidth=1.5, alpha=alpha*2)

    # Draw near plane
    for i in range(4):
        next_i = (i + 1) % 4
        ax.plot([near_points[i, 0], near_points[next_i, 0]],
               [near_points[i, 1], near_points[next_i, 1]],
               [near_points[i, 2], near_points[next_i, 2]],
               color=color, linewidth=2, alpha=alpha*2)

    # Draw far plane
    for i in range(4):
        next_i = (i + 1) % 4
        ax.plot([far_points[i, 0], far_points[next_i, 0]],
               [far_points[i, 1], far_points[next_i, 1]],
               [far_points[i, 2], far_points[next_i, 2]],
               color=color, linewidth=2, alpha=alpha*2)

    # Draw side edges
    for i in range(4):
        ax.plot([near_points[i, 0], far_points[i, 0]],
               [near_points[i, 1], far_points[i, 1]],
               [near_points[i, 2], far_points[i, 2]],
               color=color, linewidth=1.5, alpha=alpha*2)

    # Fill near and far planes
    near_verts = [near_points]
    far_verts = [far_points]

    near_poly = Poly3DCollection(near_verts, alpha=alpha, facecolor=color, edgecolor='none')
    far_poly = Poly3DCollection(far_verts, alpha=alpha, facecolor=color, edgecolor='none')

    ax.add_collection3d(near_poly)
    ax.add_collection3d(far_poly)


def plot_projection_pipeline(points_world: np.ndarray,
                             camera,
                             title: str = "Projection Pipeline"):
    """
    Visualize the complete projection pipeline in 3 panels.

    Args:
        points_world: Array of shape (N, 3) - 3D world points
        camera: PinholeCamera instance
        title: Figure title (default: "Projection Pipeline")

    Panels:
        1. World coordinates (3D)
        2. Camera coordinates (3D)
        3. Image pixels (2D)

    Examples:
        >>> from .camera_model import PinholeCamera
        >>> camera = PinholeCamera((500, 500), (320, 240), (640, 480))
        >>> points = np.array([[1, 2, 5], [2, 3, 10]])
        >>> plot_projection_pipeline(points, camera)
        >>> plt.show()
    """
    from .coordinate_systems import world_to_camera

    fig = plt.figure(figsize=(18, 5))

    # Panel 1: World coordinates
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.scatter(points_world[:, 0], points_world[:, 1], points_world[:, 2],
               c='blue', s=100, marker='o', alpha=0.8, label='Points')
    camera_center = camera.get_camera_center()
    ax1.scatter([camera_center[0]], [camera_center[1]], [camera_center[2]],
               c='red', s=200, marker='^', label='Camera')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_title('1. World Coordinates', fontsize=13, weight='bold')
    ax1.legend()
    ax1.view_init(elev=20, azim=45)

    # Panel 2: Camera coordinates
    ax2 = fig.add_subplot(132, projection='3d')
    points_camera = world_to_camera(points_world, camera.R, camera.t)
    ax2.scatter(points_camera[:, 0], points_camera[:, 1], points_camera[:, 2],
               c='green', s=100, marker='o', alpha=0.8, label='Points (cam view)')
    ax2.scatter([0], [0], [0], c='red', s=200, marker='^', label='Camera origin')
    ax2.set_xlabel('X_c')
    ax2.set_ylabel('Y_c')
    ax2.set_zlabel('Z_c (depth)')
    ax2.set_title('2. Camera Coordinates', fontsize=13, weight='bold')
    ax2.legend()
    ax2.view_init(elev=20, azim=45)

    # Panel 3: Projected pixels
    ax3 = fig.add_subplot(133)
    pixels, depths = camera.project_points(points_world, return_depth=True)
    ax3.scatter(pixels[:, 0], pixels[:, 1], c='purple', s=150, marker='s',
               alpha=0.8, label='Projected points')
    ax3.axhline(y=camera.cy, color='r', linestyle='--', alpha=0.5, label='cy')
    ax3.axvline(x=camera.cx, color='r', linestyle='--', alpha=0.5, label='cx')
    ax3.add_patch(Rectangle((0, 0), camera.image_size[0], camera.image_size[1],
                            fill=False, edgecolor='black', linewidth=2))
    ax3.set_xlim([0, camera.image_size[0]])
    ax3.set_ylim([camera.image_size[1], 0])
    ax3.set_xlabel('u (pixels)', fontsize=12, weight='bold')
    ax3.set_ylabel('v (pixels)', fontsize=12, weight='bold')
    ax3.set_title('3. Image Pixels', fontsize=13, weight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_aspect('equal')

    plt.suptitle(title, fontsize=16, weight='bold', y=1.02)
    plt.tight_layout()


def plot_3d_scene(points: np.ndarray,
                 camera=None,
                 title: str = "3D Scene",
                 point_colors=None):
    """
    General 3D scatter plot with optional camera visualization.

    Args:
        points: Array of shape (N, 3) - 3D points
        camera: Optional PinholeCamera instance to visualize
        title: Plot title (default: "3D Scene")
        point_colors: Optional array of colors for points

    Examples:
        >>> points = np.random.randn(50, 3) * 5
        >>> plot_3d_scene(points, title="Random Point Cloud")
        >>> plt.show()
    """
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Plot points
    if point_colors is not None:
        ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                  c=point_colors, s=50, alpha=0.7)
    else:
        ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                  c='blue', s=50, alpha=0.7, label='Points')

    # Plot camera if provided
    if camera is not None:
        camera_center = camera.get_camera_center()
        ax.scatter([camera_center[0]], [camera_center[1]], [camera_center[2]],
                  c='red', s=200, marker='^', label='Camera')
        draw_camera_frustum(ax, camera, near=1, far=10, color='cyan', alpha=0.2)

    ax.set_xlabel('X', fontsize=12, weight='bold')
    ax.set_ylabel('Y', fontsize=12, weight='bold')
    ax.set_zlabel('Z', fontsize=12, weight='bold')
    ax.set_title(title, fontsize=14, weight='bold')
    if camera is not None or point_colors is None:
        ax.legend()
    ax.view_init(elev=20, azim=45)
    plt.tight_layout()


def plot_ray_casting(pixels: np.ndarray,
                    camera,
                    depths: np.ndarray,
                    title: str = "Ray Casting Visualization"):
    """
    Visualize backprojected rays from pixels.

    Args:
        pixels: Array of shape (N, 2) - pixel coordinates
        camera: PinholeCamera instance
        depths: Array of shape (N,) - depth values for backprojection
        title: Plot title (default: "Ray Casting Visualization")

    Examples:
        >>> from .camera_model import PinholeCamera
        >>> camera = PinholeCamera((500, 500), (320, 240), (640, 480))
        >>> pixels = np.array([[320, 240], [400, 300]])
        >>> depths = np.array([5.0, 10.0])
        >>> plot_ray_casting(pixels, camera, depths)
        >>> plt.show()
    """
    fig = plt.figure(figsize=(16, 6))

    # Panel 1: Image with selected pixels
    ax1 = fig.add_subplot(121)
    ax1.scatter(pixels[:, 0], pixels[:, 1], c='red', s=200, marker='x',
               linewidths=4, label='Selected pixels')
    ax1.add_patch(Rectangle((0, 0), camera.image_size[0], camera.image_size[1],
                            fill=False, edgecolor='black', linewidth=2))
    ax1.axhline(y=camera.cy, color='b', linestyle='--', alpha=0.3)
    ax1.axvline(x=camera.cx, color='b', linestyle='--', alpha=0.3)
    ax1.set_xlim([0, camera.image_size[0]])
    ax1.set_ylim([camera.image_size[1], 0])
    ax1.set_xlabel('u (pixels)', fontsize=12, weight='bold')
    ax1.set_ylabel('v (pixels)', fontsize=12, weight='bold')
    ax1.set_title('Selected Pixels', fontsize=14, weight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal')

    # Panel 2: 3D rays
    ax2 = fig.add_subplot(122, projection='3d')
    camera_center = camera.get_camera_center()
    ax2.scatter([camera_center[0]], [camera_center[1]], [camera_center[2]],
               c='red', s=300, marker='^', label='Camera', zorder=10)

    # Backproject pixels and draw rays
    for i, (px, depth) in enumerate(zip(pixels, depths)):
        point_3d = camera.backproject_point(px, depth)
        ax2.scatter([point_3d[0]], [point_3d[1]], [point_3d[2]],
                   c='blue', s=100, marker='o', alpha=0.8)
        ax2.plot([camera_center[0], point_3d[0]],
                [camera_center[1], point_3d[1]],
                [camera_center[2], point_3d[2]],
                'b--', linewidth=2, alpha=0.6)

    ax2.set_xlabel('X', fontsize=12, weight='bold')
    ax2.set_ylabel('Y', fontsize=12, weight='bold')
    ax2.set_zlabel('Z', fontsize=12, weight='bold')
    ax2.set_title('Backprojected Rays', fontsize=14, weight='bold')
    ax2.legend()
    ax2.view_init(elev=20, azim=45)

    plt.suptitle(title, fontsize=16, weight='bold', y=1.0)
    plt.tight_layout()


def create_interactive_rotation_demo():
    """
    Create an interactive widget for visualizing Euler angle rotations.

    Uses ipywidgets sliders to interactively change roll, pitch, yaw angles
    and visualize the resulting 3D coordinate frame rotation.

    Notes:
        This function requires ipywidgets and is designed for Jupyter notebooks.

    Examples:
        >>> # In Jupyter notebook:
        >>> create_interactive_rotation_demo()
    """
    from .coordinate_systems import euler_to_rotation_matrix

    def visualize_rotation(roll_deg, pitch_deg, yaw_deg):
        """Callback for interactive rotation visualization."""
        # Convert to radians
        roll = np.deg2rad(roll_deg)
        pitch = np.deg2rad(pitch_deg)
        yaw = np.deg2rad(yaw_deg)

        # Compute rotation matrix
        R = euler_to_rotation_matrix(roll, pitch, yaw)

        # Create figure
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')

        # Draw world frame
        draw_coordinate_frame(ax, origin=np.array([0, 0, 0]),
                             rotation=np.eye(3), scale=2.0, label="World")

        # Draw rotated frame
        draw_coordinate_frame(ax, origin=np.array([3, 0, 0]),
                             rotation=R, scale=2.0, label="Rotated")

        # Set limits and labels
        ax.set_xlim([-1, 6])
        ax.set_ylim([-3, 3])
        ax.set_zlim([-3, 3])
        ax.set_xlabel('X', fontsize=12, weight='bold')
        ax.set_ylabel('Y', fontsize=12, weight='bold')
        ax.set_zlabel('Z', fontsize=12, weight='bold')
        ax.set_title(f'Euler Angles: Roll={roll_deg}°, Pitch={pitch_deg}°, Yaw={yaw_deg}°',
                    fontsize=14, weight='bold')
        ax.view_init(elev=20, azim=45)

        plt.tight_layout()
        plt.show()

    # Create sliders
    roll_slider = widgets.IntSlider(value=0, min=-180, max=180, step=15,
                                    description='Roll (X):')
    pitch_slider = widgets.IntSlider(value=0, min=-180, max=180, step=15,
                                     description='Pitch (Y):')
    yaw_slider = widgets.IntSlider(value=0, min=-180, max=180, step=15,
                                   description='Yaw (Z):')

    # Create interactive widget
    widgets.interact(visualize_rotation,
                    roll_deg=roll_slider,
                    pitch_deg=pitch_slider,
                    yaw_deg=yaw_slider)


def setup_3d_axes(ax,
                 xlim: Tuple[float, float] = (-10, 10),
                 ylim: Tuple[float, float] = (-10, 10),
                 zlim: Tuple[float, float] = (-10, 10)):
    """
    Configure 3D axes with standard settings.

    Args:
        ax: Matplotlib 3D axis
        xlim: X-axis limits (default: (-10, 10))
        ylim: Y-axis limits (default: (-10, 10))
        zlim: Z-axis limits (default: (-10, 10))
    """
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_zlim(zlim)
    ax.set_xlabel('X', fontsize=12, weight='bold')
    ax.set_ylabel('Y', fontsize=12, weight='bold')
    ax.set_zlabel('Z', fontsize=12, weight='bold')


def add_image_boundary(ax, width: int, height: int):
    """
    Add image boundary rectangle to 2D plot.

    Args:
        ax: Matplotlib 2D axis
        width: Image width in pixels
        height: Image height in pixels
    """
    ax.add_patch(Rectangle((0, 0), width, height,
                           fill=False, edgecolor='black', linewidth=2))
