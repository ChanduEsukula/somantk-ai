"""Unit tests for calibrated pinhole camera ray-ground-plane projection."""

from __future__ import annotations

import numpy as np

from somantk.dynamics.projection import CalibratedCamera


def test_calibrated_camera_roundtrip_ground_plane() -> None:
    # Camera at world (0, 0, 5.0) looking straight down (-Z) with +Y up in camera frame
    view = np.eye(4, dtype=np.float64)
    view[3, :3] = [0.0, 0.0, -5.0]  # world-to-cam translation in row-vector convention
    proj = np.zeros((4, 4), dtype=np.float64)
    proj[0, 0] = 1.7320508
    proj[1, 1] = 3.0792015
    proj[2, 2] = 1e-9
    proj[2, 3] = -1.0
    proj[3, 2] = 0.01

    cam = CalibratedCamera(width=1920, height=1080, view_matrix=view, proj_matrix=proj)
    world_pt = np.array([1.25, -0.75, 0.0], dtype=np.float64)
    uv = cam.project_world_to_pixel(world_pt)
    assert uv is not None

    recovered = cam.unproject_pixel_to_plane(uv[0], uv[1], plane_z=0.0)
    assert recovered is not None
    assert float(np.linalg.norm(recovered - world_pt)) < 1e-6
