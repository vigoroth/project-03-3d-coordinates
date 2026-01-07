"""
3D Coordinate Systems and Pinhole Camera Models

This package provides implementations of coordinate transformations, pinhole
camera models, and projection/backprojection functions for 3D computer vision.

Main Components:
- coordinate_systems: Transformations, rotations, homogeneous coordinates
- camera_model: PinholeCamera class
- projection: Projection and backprojection functions
- visualizer: 3D visualization utilities
- calibration: Camera calibration helpers
"""

from .coordinate_systems import (
    to_homogeneous_3d,
    from_homogeneous_3d,
    rotation_matrix_x,
    rotation_matrix_y,
    rotation_matrix_z,
    euler_to_rotation_matrix,
    world_to_camera,
    camera_to_world,
    verify_rotation_matrix
)

from .camera_model import PinholeCamera

from .projection import (
    build_intrinsic_matrix,
    perspective_projection,
    perspective_divide,
    apply_intrinsics,
    backproject_point,
    project_points_full_pipeline,
    check_points_behind_camera,
    filter_valid_projections,
    compute_ray_direction
)

from .visualizer import (
    draw_coordinate_frame,
    draw_camera_frustum,
    plot_projection_pipeline,
    plot_3d_scene,
    plot_ray_casting,
    create_interactive_rotation_demo
)

from .calibration import (
    focal_length_to_fov,
    fov_to_focal_length,
    get_kitti_intrinsics,
    load_calibration_file,
    save_calibration_file,
    decompose_projection_matrix
)

__version__ = "0.1.0"

__all__ = [
    # Coordinate systems
    "to_homogeneous_3d",
    "from_homogeneous_3d",
    "rotation_matrix_x",
    "rotation_matrix_y",
    "rotation_matrix_z",
    "euler_to_rotation_matrix",
    "world_to_camera",
    "camera_to_world",
    "verify_rotation_matrix",
    # Camera model
    "PinholeCamera",
    # Projection
    "build_intrinsic_matrix",
    "perspective_projection",
    "perspective_divide",
    "apply_intrinsics",
    "backproject_point",
    "project_points_full_pipeline",
    "check_points_behind_camera",
    "filter_valid_projections",
    "compute_ray_direction",
    # Visualization
    "draw_coordinate_frame",
    "draw_camera_frustum",
    "plot_projection_pipeline",
    "plot_3d_scene",
    "plot_ray_casting",
    "create_interactive_rotation_demo",
    # Calibration
    "focal_length_to_fov",
    "fov_to_focal_length",
    "get_kitti_intrinsics",
    "load_calibration_file",
    "save_calibration_file",
    "decompose_projection_matrix",
]
