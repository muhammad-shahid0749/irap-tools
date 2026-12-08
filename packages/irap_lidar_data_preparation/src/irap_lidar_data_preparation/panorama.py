"""Equirectangular panorama camera: projection of points and perspective views.

Conventions, checked on the Newcastle 2023 delivery by projecting high-intensity MLS points (poles,
signs, lane lines) onto the panoramas (see the README):

- The image centre column looks along `CAR_DIR`, the vehicle heading (compass bearing). Azimuth
  grows to the left towards the image's left edge: `u = (0.5 - azimuth / 360) * width`.
- Rows map linearly to elevation: `v = (0.5 - elevation / 180) * height`.
- The camera is at the pose position (`X`, `Y`, `Z`), about 2.5 m above the road.
- The panorama is in the vehicle frame. `CAR_PITCH` and `CAR_ROLL` enter the vehicle-to-world
  rotation with negated signs (see `vehicle_to_world_rotation`).
"""

import numpy as np


def vehicle_to_world_rotation(heading_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """`(3, 3)` rotation from the vehicle frame (x forward, y left, z up) to the projected CRS
    (x east, y north, z up), for the shapefile's `CAR_DIR`, `CAR_PITCH` and `CAR_ROLL`."""
    yaw = np.deg2rad(90.0 - heading_deg)
    pitch, roll = np.deg2rad(-pitch_deg), np.deg2rad(-roll_deg)
    rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    ry = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
    rx = np.array([[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]])
    return rz @ ry @ rx


def project_to_panorama(xyz: np.ndarray, camera_xyz: np.ndarray, rotation: np.ndarray,
                        image_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pixel coordinates of world points `(N, 3)` in a panorama of `(width, height)`.

    Returns:
        `u (N,)`, `v (N,)` (float pixel coordinates) and the range `(N,)` in m.
    """
    width, height = image_size
    d = (xyz - camera_xyz) @ rotation  # world -> vehicle
    azimuth = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    elevation = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    u = np.mod(0.5 - azimuth / 360.0, 1.0) * width
    v = (0.5 - elevation / 180.0) * height
    return u, v, np.linalg.norm(d, axis=1)


def render_perspective_view(
    panorama: np.ndarray,
    *,
    yaw_deg: float = 0.0,
    pitch_deg: float = -5.0,
    horizontal_fov_deg: float = 90.0,
    output_size: tuple[int, int] = (1280, 720),
    mirror: bool = False,
) -> np.ndarray:
    """A pinhole view `(H, W, C)` uint8 from an equirectangular panorama `(H, W, C)`.

    Args:
        yaw_deg: View direction relative to the vehicle heading, positive to the left.
        pitch_deg: Positive up.
        mirror: Mirror the view left-right. A view of a left-hand-traffic road mirrored looks
            like right-hand traffic, so that models trained on right-hand-traffic data (iRAP-BH,
            iRAP-Vietnam) keep their meaning of driver side and passenger side.
    """
    from scipy import ndimage

    width, height = output_size
    focal = 0.5 * width / np.tan(np.deg2rad(horizontal_fov_deg) / 2)
    cols, rows = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    # Camera rays: x forward, y left, z up.
    rays = np.stack([np.full_like(cols, focal), (width / 2 - cols), (height / 2 - rows)], axis=-1)
    cy, sy = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
    cp, sp = np.cos(np.deg2rad(pitch_deg)), np.sin(np.deg2rad(pitch_deg))
    pitch = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
    yaw = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    rays = rays @ (yaw @ pitch).T
    azimuth = np.degrees(np.arctan2(rays[..., 1], rays[..., 0]))
    elevation = np.degrees(np.arctan2(rays[..., 2], np.hypot(rays[..., 0], rays[..., 1])))
    pano_h, pano_w = panorama.shape[:2]
    u = np.mod(0.5 - azimuth / 360.0, 1.0) * pano_w - 0.5
    v = (0.5 - elevation / 180.0) * pano_h - 0.5
    channels = [ndimage.map_coordinates(panorama[..., c], [v, u], order=1, mode="wrap")
                for c in range(panorama.shape[2])]
    view = np.stack(channels, axis=-1).astype(np.uint8)
    return view[:, ::-1] if mirror else view
