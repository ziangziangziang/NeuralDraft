"""Isometric and Cabinet projection math.

All objects in NeuralDraft are defined in a right-handed 3D coordinate system
(x = right, y = up, z = toward viewer) and projected to 2D screen coordinates
(u = right, v = down) using either an isometric or cabinet projection.

Projection formula:
    u = origin_u + (x + z_u_sign * z * cos(alpha) * k) * scale
    v = origin_v + (-y + z * sin(alpha) * k) * scale

z_u_sign controls which side the z-axis recedes toward in screen space:
  +1  ("right view", azimuth −45°): z goes lower-right → top + right + front faces visible.
  −1  ("left view",  azimuth +45°): z goes lower-left  → top + left  + front faces visible.

For a left-to-right block layout the left view (+45°) is preferred: the exposed
side panel faces the gap between blocks rather than being buried by the next block.

For standard isometric (alpha=30°, k=1): the projection is symmetric.
For cabinet (alpha=45°, k=0.5): depth foreshortening is halved.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence


class ProjectionMode(Enum):
    ISOMETRIC = "isometric"
    CABINET = "cabinet"


@dataclass
class ProjectionConfig:
    """Configuration for a 2D projection of 3D coordinates.

    Attributes:
        mode: Projection style (ISOMETRIC or CABINET).
        alpha: Angle in radians of the receding z-axis from horizontal.
                Default 30° (pi/6) for isometric, 45° (pi/4) for cabinet.
        k: Foreshortening factor for the z-axis. Typically 1.0 for isometric,
           0.5 for cabinet.
        scale: Global scale factor applied after projection (pixels-per-unit).
        origin_u: Horizontal offset of the projected origin in screen space.
        origin_v: Vertical offset of the projected origin in screen space.
    """

    mode: ProjectionMode = ProjectionMode.ISOMETRIC
    alpha: float = math.pi / 6  # 30 degrees
    k: float = 1.0
    scale: float = 60.0
    origin_u: float = 0.0
    origin_v: float = 0.0
    z_u_sign: float = 1.0
    """Sign of the z-axis contribution to the u (horizontal) screen coordinate.

    Derivation: the view direction is V = Row1 × Row2 of the projection matrix.
      Row1 = (1, 0, z_u_sign·cos α)   →  u = x + z_u_sign·z·cos(α)
      Row2 = (0, −1, sin α)           →  v = −y + z·sin(α)
      V    = (z_u_sign·cos α, −sin α, −1)

    Face visibility: dot(N_outward, V) < 0 ⟹ face is visible.

    z_u_sign = +1  (z recedes lower-RIGHT on screen):
         V_x = +cos α  → screen is in +x direction → viewer is on the LEFT (-x).
         Visible faces: TOP (+y) + FRONT (+z) + LEFT (-x).

    z_u_sign = −1  (z recedes lower-LEFT on screen):
         V_x = −cos α  → screen is in -x direction → viewer is on the RIGHT (+x).
         Visible faces: TOP (+y) + FRONT (+z) + RIGHT (+x).
    """

    @classmethod
    def isometric(cls, scale: float = 60.0, origin_u: float = 0.0, origin_v: float = 0.0) -> "ProjectionConfig":
        """Standard isometric: viewer upper-LEFT (z_u_sign=+1, z→lower-right).

        Visible faces: top + LEFT + front.
        Default for left-to-right layouts — the LEFT (leading) face of each
        block is exposed in the gap to the left of it.
        """
        return cls(
            mode=ProjectionMode.ISOMETRIC,
            alpha=math.pi / 6,
            k=1.0,
            scale=scale,
            origin_u=origin_u,
            origin_v=origin_v,
            z_u_sign=1.0,
        )

    @classmethod
    def isometric_right(cls, scale: float = 60.0, origin_u: float = 0.0, origin_v: float = 0.0) -> "ProjectionConfig":
        """Right-viewer isometric: viewer upper-RIGHT (z_u_sign=−1, z→lower-left).

        Visible faces: top + RIGHT + front.
        Use when you want the trailing (right) face of each block to be visible,
        e.g. for right-to-left reading order or explicit right-panel emphasis.
        """
        return cls(
            mode=ProjectionMode.ISOMETRIC,
            alpha=math.pi / 6,
            k=1.0,
            scale=scale,
            origin_u=origin_u,
            origin_v=origin_v,
            z_u_sign=-1.0,
        )

    @classmethod
    def cabinet(cls, scale: float = 60.0, origin_u: float = 0.0, origin_v: float = 0.0) -> "ProjectionConfig":
        """Cabinet projection (alpha=45°, k=0.5) — less depth distortion."""
        return cls(
            mode=ProjectionMode.CABINET,
            alpha=math.pi / 4,
            k=0.5,
            scale=scale,
            origin_u=origin_u,
            origin_v=origin_v,
            z_u_sign=1.0,
        )


class Projector:
    """Projects 3D points to 2D screen coordinates using a :class:`ProjectionConfig`.

    Example::

        proj = Projector(ProjectionConfig.isometric(scale=80))
        u, v = proj.project(1.0, 0.5, 0.0)
    """

    def __init__(self, config: ProjectionConfig | None = None) -> None:
        self.config = config or ProjectionConfig.isometric()

    def project(self, x: float, y: float, z: float) -> tuple[float, float]:
        """Project a single 3D point to (u, v) screen coordinates.

        Uses the cabinet/isometric formula:
            u = origin_u + (x + z * cos(alpha) * k) * scale
            v = origin_v + (-y + z * sin(alpha) * k) * scale

        The v-axis is flipped (negative y) so that y=up in 3D maps to
        v=up in the rendered output (SVG y-axis points down).

        Args:
            x: Right-ward position in 3D space.
            y: Upward position in 3D space.
            z: Depth position in 3D space (toward viewer).

        Returns:
            A tuple (u, v) giving screen-space pixel coordinates.
        """
        cfg = self.config
        cos_a = math.cos(cfg.alpha)
        sin_a = math.sin(cfg.alpha)
        u = cfg.origin_u + (x + cfg.z_u_sign * z * cos_a * cfg.k) * cfg.scale
        v = cfg.origin_v + (-y + z * sin_a * cfg.k) * cfg.scale
        return u, v

    def project_many(self, points: Sequence[tuple[float, float, float]]) -> list[tuple[float, float]]:
        """Project a sequence of 3D points, preserving order.

        Args:
            points: Sequence of (x, y, z) tuples.

        Returns:
            List of (u, v) screen-space tuples in the same order.
        """
        return [self.project(x, y, z) for x, y, z in points]

    def depth_key(self, x: float, y: float, z: float) -> float:
        """Return a scalar depth value suitable for painter's-algorithm sorting.

        Larger values are farther from the viewer and should be drawn first.
        """
        # Use negative z plus a y contribution so floor tiles sort correctly.
        return -(z - y * 0.01)
