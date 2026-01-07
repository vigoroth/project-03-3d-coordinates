"""
Pinhole Camera Model

This module provides the PinholeCamera class that encapsulates the complete
projection pipeline with intrinsic and extrinsic parameters.

Extracted from Notebook 2, cells 31-34
"""

import numpy as np
from typing import Tuple, Optional, Union
from .coordinate_systems import world_to_camera, camera_to_world
from .projection import (
    build_intrinsic_matrix, perspective_projection, apply_intrinsics,
    backproject_point as backproject_point_raw
)


class PinholeCamera:
    """
    Pinhole camera model with full projection pipeline.

    This class encapsulates the pinhole camera model with both intrinsic
    parameters (focal length, principal point) and extrinsic parameters
    (rotation, translation).

    Attributes:
        K: 3x3 intrinsic matrix
        R: 3x3 rotation matrix (world → camera)
        t: 3x1 translation vector
        image_size: (width, height) in pixels
        fx, fy: Focal lengths in pixels
        cx, cy: Principal point coordinates in pixels
    """

    def __init__(self,
                 focal_length: Tuple[float, float],
                 principal_point: Tuple[float, float],
                 image_size: Tuple[int, int],
                 R: Optional[np.ndarray] = None,
                 t: Optional[np.ndarray] = None):
        """
        Initialize pinhole camera.

        Args:
            focal_length: (fx, fy) in pixels
            principal_point: (cx, cy) in pixels
            image_size: (width, height) in pixels
            R: 3x3 rotation matrix (default: identity)
            t: 3x1 or (3,) translation vector (default: zeros)

        Examples:
            >>> camera = PinholeCamera(
            ...     focal_length=(500, 500),
            ...     principal_point=(320, 240),
            ...     image_size=(640, 480)
            ... )
        """
        self.fx, self.fy = focal_length
        self.cx, self.cy = principal_point
        self.image_size = image_size

        # Build intrinsic matrix
        self.K = build_intrinsic_matrix(self.fx, self.fy, self.cx, self.cy)

        # Set extrinsics (default: camera at origin, no rotation)
        self.R = np.eye(3) if R is None else R.copy()
        self.t = np.zeros(3) if t is None else np.asarray(t).flatten().copy()

    def project_points(self,
                      points_world: np.ndarray,
                      return_depth: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Project 3D world points to 2D image pixels.

        Args:
            points_world: Array of shape (N, 3) - points in world coords
            return_depth: If True, also return depth values

        Returns:
            If return_depth is False:
                pixels: Array of shape (N, 2) - pixel coordinates
            If return_depth is True:
                (pixels, depths): Tuple of arrays

        Examples:
            >>> camera = PinholeCamera((500, 500), (320, 240), (640, 480))
            >>> points = np.array([[1, 2, 5], [2, 3, 10]])
            >>> pixels = camera.project_points(points)
            >>> pixels.shape
            (2, 2)
        """
        # World → Camera
        points_camera = world_to_camera(points_world, self.R, self.t)

        # Perspective projection
        normalized = perspective_projection(points_camera)

        # Apply intrinsics
        pixels = apply_intrinsics(normalized, self.K)

        if return_depth:
            if points_camera.ndim == 1:
                depths = points_camera[2]
            else:
                depths = points_camera[:, 2]
            return pixels, depths
        else:
            return pixels

    def backproject_point(self, pixel: np.ndarray, depth: float) -> np.ndarray:
        """
        Backproject 2D pixel with known depth to 3D world point.

        Args:
            pixel: Array of shape (2,) - pixel coordinates (u, v)
            depth: Depth value Z_c in camera coordinates

        Returns:
            Array of shape (3,) - 3D point in world coordinates

        Examples:
            >>> camera = PinholeCamera((500, 500), (320, 240), (640, 480))
            >>> pixel = np.array([400, 300])
            >>> point_3d = camera.backproject_point(pixel, depth=5.0)
            >>> point_3d.shape
            (3,)
        """
        return backproject_point_raw(pixel, depth, self.fx, self.fy,
                                     self.cx, self.cy, self.R, self.t)

    def look_at(self,
               camera_pos: np.ndarray,
               target: np.ndarray,
               up: np.ndarray = np.array([0, -1, 0])):
        """
        Position camera to look at a target point (OpenGL gluLookAt style).

        Args:
            camera_pos: Camera position in world coordinates (3,)
            target: Point to look at in world coordinates (3,)
            up: Up direction vector (default: [0, -1, 0] for Y-down convention)

        Notes:
            This automatically computes the rotation matrix R and translation
            vector t such that the camera is positioned at camera_pos and
            points toward target with the specified up direction.

        Examples:
            >>> camera = PinholeCamera((500, 500), (320, 240), (640, 480))
            >>> camera.look_at(
            ...     camera_pos=np.array([5, 3, 10]),
            ...     target=np.array([0, 0, 0]),
            ...     up=np.array([0, -1, 0])
            ... )
        """
        camera_pos = np.asarray(camera_pos).flatten()
        target = np.asarray(target).flatten()
        up = np.asarray(up).flatten()

        # Compute camera axes
        # Z-axis: points from camera to target (forward direction)
        z_axis = (target - camera_pos) / np.linalg.norm(target - camera_pos)

        # X-axis: perpendicular to up and z (right direction)
        x_axis = np.cross(up, z_axis)
        x_axis = x_axis / np.linalg.norm(x_axis)

        # Y-axis: perpendicular to x and z (down direction)
        y_axis = np.cross(z_axis, x_axis)

        # Rotation matrix: world → camera
        # Rows are the camera axes expressed in world coordinates
        self.R = np.vstack([x_axis, y_axis, z_axis])

        # Translation vector
        self.t = -self.R @ camera_pos

    def get_camera_center(self) -> np.ndarray:
        """
        Get camera position in world coordinates.

        Returns:
            Camera center C = -R^T @ t

        Examples:
            >>> camera = PinholeCamera((500, 500), (320, 240), (640, 480))
            >>> camera.look_at(np.array([5, 3, 10]), np.array([0, 0, 0]))
            >>> center = camera.get_camera_center()
            >>> np.allclose(center, [5, 3, 10])
            True
        """
        return -self.R.T @ self.t

    def is_in_front(self,
                   points_world: np.ndarray,
                   min_depth: float = 0.01) -> Union[bool, np.ndarray]:
        """
        Check if points are in front of the camera.

        Args:
            points_world: Array of shape (N, 3) or (3,)
            min_depth: Minimum valid depth (default: 0.01)

        Returns:
            Boolean or boolean array of shape (N,)

        Examples:
            >>> camera = PinholeCamera((500, 500), (320, 240), (640, 480))
            >>> points = np.array([[1, 2, 5], [1, 2, -1]])
            >>> camera.is_in_front(points)
            array([ True, False])
        """
        points_camera = world_to_camera(points_world, self.R, self.t)

        if points_camera.ndim == 1:
            return points_camera[2] > min_depth
        else:
            return points_camera[:, 2] > min_depth

    def set_extrinsics(self, R: np.ndarray, t: np.ndarray):
        """
        Update camera pose (extrinsic parameters).

        Args:
            R: 3x3 rotation matrix
            t: 3x1 or (3,) translation vector

        Examples:
            >>> camera = PinholeCamera((500, 500), (320, 240), (640, 480))
            >>> R = np.eye(3)
            >>> t = np.array([1, 2, 3])
            >>> camera.set_extrinsics(R, t)
        """
        self.R = R.copy()
        self.t = np.asarray(t).flatten().copy()

    def get_projection_matrix(self) -> np.ndarray:
        """
        Get the complete 3x4 projection matrix P = K @ [R|t].

        Returns:
            3x4 projection matrix P

        Notes:
            The projection matrix P combines intrinsics and extrinsics:
            λ * [u, v, 1]^T = P @ [X_w, Y_w, Z_w, 1]^T

        Examples:
            >>> camera = PinholeCamera((500, 500), (320, 240), (640, 480))
            >>> P = camera.get_projection_matrix()
            >>> P.shape
            (3, 4)
        """
        # Combine R and t into [R|t]
        Rt = np.hstack([self.R, self.t.reshape(3, 1)])

        # P = K @ [R|t]
        return self.K @ Rt

    def is_point_visible(self, pixel: np.ndarray) -> bool:
        """
        Check if pixel is within image boundaries.

        Args:
            pixel: Array of shape (2,) - pixel coordinates (u, v)

        Returns:
            True if pixel is within image bounds

        Examples:
            >>> camera = PinholeCamera((500, 500), (320, 240), (640, 480))
            >>> camera.is_point_visible(np.array([100, 100]))
            True
            >>> camera.is_point_visible(np.array([700, 500]))
            False
        """
        u, v = pixel
        width, height = self.image_size
        return (0 <= u < width) and (0 <= v < height)

    def get_field_of_view(self) -> Tuple[float, float]:
        """
        Compute horizontal and vertical field of view.

        Returns:
            (fov_h, fov_v): Field of view in degrees

        Formula:
            FOV = 2 * arctan(dimension / (2 * focal_length))

        Examples:
            >>> camera = PinholeCamera((500, 500), (320, 240), (640, 480))
            >>> fov_h, fov_v = camera.get_field_of_view()
            >>> 50 < fov_h < 70  # Typical webcam FOV
            True
        """
        width, height = self.image_size

        fov_h_rad = 2 * np.arctan(width / (2 * self.fx))
        fov_v_rad = 2 * np.arctan(height / (2 * self.fy))

        fov_h_deg = np.rad2deg(fov_h_rad)
        fov_v_deg = np.rad2deg(fov_v_rad)

        return fov_h_deg, fov_v_deg

    def __repr__(self) -> str:
        """String representation of the camera."""
        camera_center = self.get_camera_center()
        fov_h, fov_v = self.get_field_of_view()

        return (f"PinholeCamera(\n"
                f"  focal_length=({self.fx:.1f}, {self.fy:.1f}),\n"
                f"  principal_point=({self.cx:.1f}, {self.cy:.1f}),\n"
                f"  image_size={self.image_size},\n"
                f"  camera_center={camera_center},\n"
                f"  fov=({fov_h:.1f}°, {fov_v:.1f}°)\n"
                f")")
