"""
Camera Calibration Utilities

This module provides functions for working with camera calibration parameters:
- FOV and focal length conversions
- KITTI dataset parameters
- Loading and saving calibration files
- Projection matrix decomposition

Extracted from Notebook 2, cells 6 and 14
"""

import numpy as np
import json
import yaml
from typing import Dict, Tuple, Optional
from pathlib import Path
from .projection import build_intrinsic_matrix


def focal_length_to_fov(focal_length: float, sensor_size: float) -> float:
    """
    Convert focal length to field of view.

    Args:
        focal_length: Focal length in pixels
        sensor_size: Sensor dimension (width or height) in pixels

    Returns:
        Field of view in degrees

    Formula:
        FOV = 2 * arctan(d / 2f)

    Examples:
        >>> fov = focal_length_to_fov(500, 640)
        >>> 60 < fov < 70
        True
    """
    fov_rad = 2 * np.arctan(sensor_size / (2 * focal_length))
    return np.rad2deg(fov_rad)


def fov_to_focal_length(fov_deg: float, sensor_size: float) -> float:
    """
    Convert field of view to focal length.

    Args:
        fov_deg: Field of view in degrees
        sensor_size: Sensor dimension in pixels

    Returns:
        Focal length in pixels

    Formula:
        f = d / (2 * tan(FOV / 2))

    Examples:
        >>> focal_length = fov_to_focal_length(60, 640)
        >>> 500 < focal_length < 600
        True
    """
    fov_rad = np.deg2rad(fov_deg)
    return sensor_size / (2 * np.tan(fov_rad / 2))


def get_kitti_intrinsics() -> np.ndarray:
    """
    Get KITTI dataset intrinsic matrix (left color camera, cam2).

    Returns:
        3x3 intrinsic matrix K

    KITTI Parameters:
        - fx = 721.5377
        - fy = 721.5377
        - cx = 609.5593
        - cy = 172.8540
        - Image size: 1242 × 375 pixels

    Examples:
        >>> K = get_kitti_intrinsics()
        >>> K.shape
        (3, 3)
        >>> K[0, 0]  # fx
        721.5377
    """
    fx = 721.5377
    fy = 721.5377
    cx = 609.5593
    cy = 172.8540
    return build_intrinsic_matrix(fx, fy, cx, cy)


def load_calibration_file(filepath: str) -> Dict:
    """
    Load camera calibration from file.

    Supports:
    - JSON format (.json)
    - YAML format (.yaml, .yml)
    - KITTI format (.txt)

    Args:
        filepath: Path to calibration file

    Returns:
        Dictionary with calibration parameters

    KITTI Format Example:
        P0: 7.215377e+02 0.000000e+00 6.095593e+02 0.000000e+00 ...
        P2: 7.215377e+02 0.000000e+00 6.095593e+02 4.485728e+01 ...

    JSON Format Example:
        {
          "camera_name": "Webcam",
          "focal_length": [500, 500],
          "principal_point": [320, 240],
          "image_size": [640, 480]
        }

    Examples:
        >>> # calib = load_calibration_file("kitti_cam2.txt")
        >>> # calib['focal_length']
        [721.5377, 721.5377]
    """
    filepath = Path(filepath)

    if filepath.suffix == '.json':
        with open(filepath, 'r') as f:
            return json.load(f)

    elif filepath.suffix in ['.yaml', '.yml']:
        with open(filepath, 'r') as f:
            return yaml.safe_load(f)

    elif filepath.suffix == '.txt':
        # KITTI format
        calib = {}
        with open(filepath, 'r') as f:
            for line in f:
                if ':' in line:
                    key, values = line.split(':', 1)
                    values = np.array([float(x) for x in values.strip().split()])

                    # P matrices are 3x4
                    if key.startswith('P'):
                        calib[key] = values.reshape(3, 4)

        # Extract intrinsics from P2 (left color camera)
        if 'P2' in calib:
            P2 = calib['P2']
            fx = P2[0, 0]
            fy = P2[1, 1]
            cx = P2[0, 2]
            cy = P2[1, 2]

            return {
                'camera_name': 'KITTI_cam2',
                'focal_length': [fx, fy],
                'principal_point': [cx, cy],
                'P_matrices': calib
            }

        return calib

    else:
        raise ValueError(f"Unsupported file format: {filepath.suffix}")


def save_calibration_file(calibration: Dict, filepath: str):
    """
    Save camera calibration to file.

    Args:
        calibration: Dictionary with calibration parameters
        filepath: Path to output file

    Supports:
    - JSON format (.json)
    - YAML format (.yaml, .yml)

    Examples:
        >>> calib = {
        ...     'camera_name': 'MyCamera',
        ...     'focal_length': [500, 500],
        ...     'principal_point': [320, 240],
        ...     'image_size': [640, 480]
        ... }
        >>> # save_calibration_file(calib, "mycamera.json")
    """
    filepath = Path(filepath)

    if filepath.suffix == '.json':
        with open(filepath, 'w') as f:
            json.dump(calibration, f, indent=2)

    elif filepath.suffix in ['.yaml', '.yml']:
        with open(filepath, 'w') as f:
            yaml.dump(calibration, f, default_flow_style=False)

    else:
        raise ValueError(f"Unsupported file format: {filepath.suffix}")


def decompose_projection_matrix(P: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Decompose projection matrix P = K @ [R|t] into intrinsics and extrinsics.

    Args:
        P: 3x4 projection matrix

    Returns:
        K: 3x3 intrinsic matrix
        R: 3x3 rotation matrix
        t: 3x1 translation vector

    Method:
        Uses RQ decomposition on the left 3x3 block of P to extract K and R.

    Notes:
        - K is upper triangular
        - R is orthogonal (rotation)
        - May need to adjust signs to ensure K has positive diagonal

    Examples:
        >>> # Create test P matrix
        >>> K_test = build_intrinsic_matrix(500, 500, 320, 240)
        >>> R_test = np.eye(3)
        >>> t_test = np.array([[1], [2], [3]])
        >>> P_test = K_test @ np.hstack([R_test, t_test])
        >>> K, R, t = decompose_projection_matrix(P_test)
        >>> np.allclose(K, K_test)
        True
    """
    # Extract left 3x3 block
    M = P[:, :3]

    # RQ decomposition: M = K @ R
    # We use QR on M^T, then transpose back
    Q, R_upper = np.linalg.qr(M.T)

    # K is the transpose of R_upper, R is the transpose of Q
    K = R_upper.T
    R = Q.T

    # Ensure K has positive diagonal elements
    # (RQ decomposition may have negative diagonal)
    signs = np.sign(np.diag(K))
    signs[signs == 0] = 1  # Handle zero diagonal (shouldn't happen for valid K)

    T = np.diag(signs)
    K = K @ T
    R = T @ R

    # Normalize K (make K[2,2] = 1)
    K = K / K[2, 2]

    # Extract translation: t = K^(-1) @ P[:, 3]
    t = np.linalg.inv(K) @ P[:, 3]

    return K, R, t.reshape(3, 1)


def create_calibration_dict(camera_name: str,
                            focal_length: Tuple[float, float],
                            principal_point: Tuple[float, float],
                            image_size: Tuple[int, int],
                            distortion: Optional[Tuple] = None) -> Dict:
    """
    Create a calibration dictionary with standard format.

    Args:
        camera_name: Name of the camera
        focal_length: (fx, fy) in pixels
        principal_point: (cx, cy) in pixels
        image_size: (width, height) in pixels
        distortion: Optional distortion coefficients (k1, k2, p1, p2, k3)

    Returns:
        Calibration dictionary

    Examples:
        >>> calib = create_calibration_dict(
        ...     "Webcam",
        ...     (500, 500),
        ...     (320, 240),
        ...     (640, 480)
        ... )
        >>> calib['camera_name']
        'Webcam'
    """
    calib = {
        'camera_name': camera_name,
        'focal_length': list(focal_length),
        'principal_point': list(principal_point),
        'image_size': list(image_size)
    }

    if distortion is not None:
        calib['distortion'] = list(distortion)

    return calib
