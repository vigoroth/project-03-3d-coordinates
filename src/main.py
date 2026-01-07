"""
Main Demo Script

Demonstrates all features of the 3D coordinate systems and pinhole camera
models package.

Run this script to see:
1. Coordinate transformations
2. Camera projection
3. Backprojection
4. Visualizations
"""

import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path

# Dual import strategy - works both as module and direct script
try:
    # Try relative imports first (when run as module: python -m src.main)
    from .coordinate_systems import (
        to_homogeneous_3d, from_homogeneous_3d,
        euler_to_rotation_matrix, world_to_camera, camera_to_world
    )
    from .camera_model import PinholeCamera
    from .projection import build_intrinsic_matrix
    from .visualizer import (
        draw_coordinate_frame, draw_camera_frustum,
        plot_projection_pipeline, plot_3d_scene
    )
    from .calibration import get_kitti_intrinsics, focal_length_to_fov
except ImportError:
    # Fallback to adding project root to path (when run directly: python src/main.py)
    import sys
    from pathlib import Path
    # Add project root so 'src' is recognized as a package
    project_root = Path(__file__).parent.parent
    sys.path.insert(0, str(project_root))

    from src.coordinate_systems import (
        to_homogeneous_3d, from_homogeneous_3d,
        euler_to_rotation_matrix, world_to_camera, camera_to_world
    )
    from src.camera_model import PinholeCamera
    from src.projection import build_intrinsic_matrix
    from src.visualizer import (
        draw_coordinate_frame, draw_camera_frustum,
        plot_projection_pipeline, plot_3d_scene
    )
    from src.calibration import get_kitti_intrinsics, focal_length_to_fov


def demo_coordinate_transformations():
    """Demo 1: Coordinate transformations."""
    print("="*70)
    print("DEMO 1: Coordinate Transformations")
    print("="*70)

    # Create test point
    point_world = np.array([5, 3, 8])
    print(f"\nWorld point: {point_world}")

    # Test homogeneous coordinates
    point_h = to_homogeneous_3d(point_world)
    print(f"Homogeneous: {point_h}")

    point_recovered = from_homogeneous_3d(point_h)
    print(f"Back to Euclidean: {point_recovered}")

    # Test rotation
    roll, pitch, yaw = np.deg2rad([30, 45, 60])
    R = euler_to_rotation_matrix(roll, pitch, yaw)
    print(f"\nRotation matrix (roll=30°, pitch=45°, yaw=60°):")
    print(R)
    print(f"Determinant (should be 1): {np.linalg.det(R):.6f}")

    # Test world-camera transformation
    t = np.array([1, 2, 3])
    point_camera = world_to_camera(point_world, R, t)
    print(f"\nCamera coordinates: {point_camera}")

    point_world_recovered = camera_to_world(point_camera, R, t)
    print(f"Back to world: {point_world_recovered}")
    print(f"Round-trip error: {np.linalg.norm(point_world - point_world_recovered):.2e}")


def demo_camera_projection():
    """Demo 2: Camera projection and backprojection."""
    print("\n" + "="*70)
    print("DEMO 2: Camera Projection and Backprojection")
    print("="*70)

    # Create camera
    camera = PinholeCamera(
        focal_length=(500, 500),
        principal_point=(320, 240),
        image_size=(640, 480)
    )

    # Position camera
    camera.look_at(
        camera_pos=np.array([5, 3, -5]),
        target=np.array([0, 0, 0]),
        up=np.array([0, -1, 0])
    )

    print("\nCamera configuration:")
    print(camera)

    # Create test cube
    cube = np.array([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]
    ])

    print(f"\nProjecting {len(cube)} cube vertices...")

    # Project
    pixels, depths = camera.project_points(cube, return_depth=True)

    # Check visibility
    in_front = camera.is_in_front(cube)
    print(f"Points in front of camera: {np.sum(in_front)}/{len(cube)}")

    # Show sample projections
    print("\nSample projections:")
    print("  World (X, Y, Z)      → Pixel (u, v)     | Depth")
    print("  " + "="*55)
    for i in range(min(4, len(cube))):
        if in_front[i]:
            print(f"  ({cube[i,0]:5.1f}, {cube[i,1]:5.1f}, {cube[i,2]:5.1f})  → "
                  f"({pixels[i,0]:6.1f}, {pixels[i,1]:6.1f}) | {depths[i]:6.2f}")

    # Test backprojection
    print("\nBackprojection test (round-trip):")
    for i in range(min(3, len(cube))):
        if in_front[i]:
            recovered_point = camera.backproject_point(pixels[i], depths[i])
            error = np.linalg.norm(cube[i] - recovered_point)
            print(f"  Point {i+1}: error = {error:.2e}")


def demo_kitti_camera():
    """Demo 3: KITTI dataset camera."""
    print("\n" + "="*70)
    print("DEMO 3: KITTI Dataset Camera Parameters")
    print("="*70)

    # Get KITTI intrinsics
    K_kitti = get_kitti_intrinsics()

    print("\nKITTI Camera 2 (Left Color):")
    print("Image size: 1242 × 375 pixels")
    print("\nIntrinsic matrix:")
    print(K_kitti)

    # Extract parameters
    fx = K_kitti[0, 0]
    fy = K_kitti[1, 1]
    cx = K_kitti[0, 2]
    cy = K_kitti[1, 2]

    print(f"\nFocal lengths: fx={fx:.2f}, fy={fy:.2f}")
    print(f"Principal point: cx={cx:.2f}, cy={cy:.2f}")

    # Compute FOV
    fov_h = focal_length_to_fov(fx, 1242)
    fov_v = focal_length_to_fov(fy, 375)

    print(f"\nField of view:")
    print(f"  Horizontal: {fov_h:.1f}°")
    print(f"  Vertical: {fov_v:.1f}°")
    print(f"\nNote: Narrow FOV suitable for autonomous driving")


def demo_visualization():
    """Demo 4: 3D visualizations."""
    print("\n" + "="*70)
    print("DEMO 4: 3D Visualizations")
    print("="*70)
    print("\nGenerating visualizations...")

    # Create camera
    camera = PinholeCamera(
        focal_length=(500, 500),
        principal_point=(320, 240),
        image_size=(640, 480)
    )
    camera.look_at(
        camera_pos=np.array([8, 5, -8]),
        target=np.array([0, 0, 0])
    )

    # Create cube
    cube = np.array([
        [-2, -2, -2], [2, -2, -2], [2, 2, -2], [-2, 2, -2],
        [-2, -2, 2], [2, -2, 2], [2, 2, 2], [-2, 2, 2]
    ])

    # Visualization 1: Projection pipeline
    print("1. Projection pipeline (3 panels)...")
    plot_projection_pipeline(cube, camera, "Projection Pipeline Demo")
    plt.savefig("results/visualizations/projection_pipeline.png", dpi=150, bbox_inches='tight')
    print("   Saved to: results/visualizations/projection_pipeline.png")

    # Visualization 2: 3D scene with camera
    print("2. 3D scene with camera frustum...")
    plot_3d_scene(cube, camera, "3D Scene with Camera")
    plt.savefig("results/visualizations/3d_scene.png", dpi=150, bbox_inches='tight')
    print("   Saved to: results/visualizations/3d_scene.png")

    plt.close('all')
    print("\nVisualizations complete!")


def demo_scene_loading():
    """Demo 5: Load and visualize 3D scene from file."""
    print("\n" + "="*70)
    print("DEMO 5: Load and Visualize 3D Scene")
    print("="*70)

    scene_file = Path("data/scenes/cube.json")

    if not scene_file.exists():
        print(f"\nScene file not found: {scene_file}")
        print("Skipping this demo.")
        return

    # Load scene
    with open(scene_file, 'r') as f:
        scene_data = json.load(f)

    print(f"\nLoaded scene: {scene_data.get('name', 'Unknown')}")

    vertices = np.array(scene_data.get('vertices', []))
    print(f"Vertices: {len(vertices)}")

    if len(vertices) > 0:
        # Create camera
        camera = PinholeCamera(
            focal_length=(500, 500),
            principal_point=(320, 240),
            image_size=(640, 480)
        )
        camera.look_at(
            camera_pos=np.array([5, 3, -5]),
            target=np.array([0, 0, 0])
        )

        # Project and visualize
        pixels, depths = camera.project_points(vertices, return_depth=True)
        in_front = camera.is_in_front(vertices)

        print(f"Visible vertices: {np.sum(in_front)}/{len(vertices)}")
        print(f"Depth range: {depths[in_front].min():.2f} to {depths[in_front].max():.2f}m")


def main():
    """Run all demos."""
    print("\n" + "#"*70)
    print("#" + " "*68 + "#")
    print("#" + " "*16 + "3D Coordinate Systems Demo" + " "*26 + "#")
    print("#" + " "*68 + "#")
    print("#"*70 + "\n")

    # Create output directories
    Path("results/projections").mkdir(parents=True, exist_ok=True)
    Path("results/visualizations").mkdir(parents=True, exist_ok=True)

    # Run demos
    demo_coordinate_transformations()
    demo_camera_projection()
    demo_kitti_camera()
    demo_visualization()
    demo_scene_loading()

    print("\n" + "="*70)
    print("All demos completed successfully!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
