"""Camera calibration and ray-ground-plane (z=0) 3D projection utilities.

Uses NVIDIA Isaac Sim `cameraProjection` (4x4) and `cameraViewTransform` (4x4)
from `camera_params.jsonl` to unproject 2D pixel coordinates onto the warehouse
ground plane (z = 0 in Z-up world coordinates, metersPerSceneUnit = 1.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CalibratedCamera:
    """Per-frame pinhole camera matrices loaded from `camera_params.jsonl`."""

    width: int
    height: int
    view_matrix: np.ndarray  # 4x4 row-major world-to-camera matrix
    proj_matrix: np.ndarray  # 4x4 row-major projection matrix
    meters_per_unit: float = 1.0

    @classmethod
    def from_jsonl_record(cls, rec: dict[str, Any]) -> CalibratedCamera:
        w, h = rec["renderProductResolution"]
        view = np.asarray(rec["cameraViewTransform"], dtype=np.float64).reshape(4, 4)
        proj = np.asarray(rec["cameraProjection"], dtype=np.float64).reshape(4, 4)
        mpu = float(rec.get("metersPerSceneUnit", 1.0))
        return cls(
            width=int(w),
            height=int(h),
            view_matrix=view,
            proj_matrix=proj,
            meters_per_unit=mpu,
        )

    def project_world_to_pixel(self, world_xyz: np.ndarray) -> tuple[float, float] | None:
        """Project a 3D world point (x, y, z) to 2D image pixel (u, v) using row-vector USD convention."""
        p = np.array([world_xyz[0], world_xyz[1], world_xyz[2], 1.0], dtype=np.float64)
        clip = p @ self.view_matrix @ self.proj_matrix
        if abs(clip[3]) < 1e-8:
            return None
        ndc_x = clip[0] / clip[3]
        ndc_y = clip[1] / clip[3]
        u = (ndc_x * 0.5 + 0.5) * self.width
        v = (0.5 - ndc_y * 0.5) * self.height
        return float(u), float(v)

    def unproject_pixel_to_plane(
        self,
        u: float,
        v: float,
        plane_z: float = 0.0,
    ) -> np.ndarray | None:
        """Intersect the camera ray through pixel (u, v) with horizontal plane z = plane_z.

        Uses the exact pinhole focal scales from Isaac Sim's `cameraProjection`
        (`P[0,0]`, `P[1,1]`) and row-major `cameraViewTransform` (`world -> cam`,
        OpenGL/USD camera looking along `-Z`).
        """
        fx_ndc = float(self.proj_matrix[0, 0])
        fy_ndc = float(self.proj_matrix[1, 1])
        if abs(fx_ndc) < 1e-8 or abs(fy_ndc) < 1e-8:
            return None

        ndc_x = (2.0 * u / self.width) - 1.0
        ndc_y = 1.0 - (2.0 * v / self.height)

        # Ray direction in camera frame (OpenGL/USD right-handed: +X right, +Y up, -Z forward)
        ray_cam = np.array([ndc_x / fx_ndc, ndc_y / fy_ndc, -1.0], dtype=np.float64)

        try:
            inv_view = np.linalg.inv(self.view_matrix)
        except np.linalg.LinAlgError:
            return None

        # Row-vector convention: p_world = p_cam @ inv_view
        cam_origin = inv_view[3, :3]
        ray_world = ray_cam @ inv_view[:3, :3]
        norm = float(np.linalg.norm(ray_world))
        if norm < 1e-8:
            return None
        ray_world = ray_world / norm

        if abs(ray_world[2]) < 1e-6:
            return None
        t = (plane_z - cam_origin[2]) / ray_world[2]
        if t <= 0.0:
            return None

        hit = cam_origin + t * ray_world
        return hit * self.meters_per_unit
