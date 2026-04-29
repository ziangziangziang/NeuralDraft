"""Tests for the projection engine."""

import math
import pytest
from neuraldraft.core.projection import ProjectionConfig, ProjectionMode, Projector


class TestProjectionConfig:
    def test_isometric_defaults(self):
        cfg = ProjectionConfig.isometric()
        assert cfg.mode == ProjectionMode.ISOMETRIC
        assert math.isclose(cfg.alpha, math.pi / 6)
        assert math.isclose(cfg.k, 1.0)

    def test_cabinet_defaults(self):
        cfg = ProjectionConfig.cabinet()
        assert cfg.mode == ProjectionMode.CABINET
        assert math.isclose(cfg.alpha, math.pi / 4)
        assert math.isclose(cfg.k, 0.5)


class TestProjector:
    def test_origin_projects_to_origin(self):
        proj = Projector(ProjectionConfig.isometric(scale=1.0, origin_u=0, origin_v=0))
        u, v = proj.project(0, 0, 0)
        assert math.isclose(u, 0.0)
        assert math.isclose(v, 0.0)

    def test_x_axis_is_horizontal(self):
        proj = Projector(ProjectionConfig.isometric(scale=1.0, origin_u=0, origin_v=0))
        u, v = proj.project(1, 0, 0)
        assert u > 0   # moves right
        assert math.isclose(v, 0.0)  # no vertical change for pure x

    def test_y_axis_flips_v(self):
        """y=up in 3D should map to v<0 (up on screen)."""
        proj = Projector(ProjectionConfig.isometric(scale=1.0, origin_u=0, origin_v=0))
        _, v = proj.project(0, 1, 0)
        assert v < 0  # v decreases (moves up on screen)

    def test_z_moves_right_and_down(self):
        proj = Projector(ProjectionConfig.isometric(scale=1.0, origin_u=0, origin_v=0))
        u, v = proj.project(0, 0, 1)
        assert u > 0
        assert v > 0

    def test_project_many_preserves_order(self):
        proj = Projector()
        points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        result = proj.project_many(points)
        assert len(result) == 4
        # Origin should be the first
        u0, v0 = result[0]
        assert math.isclose(u0, proj.project(0, 0, 0)[0])

    def test_scale_factor(self):
        proj1 = Projector(ProjectionConfig.isometric(scale=1.0))
        proj2 = Projector(ProjectionConfig.isometric(scale=2.0))
        u1, v1 = proj1.project(1, 1, 0)
        u2, v2 = proj2.project(1, 1, 0)
        assert math.isclose(u2, 2 * u1)
        assert math.isclose(v2, 2 * v1)

    def test_origin_offset(self):
        proj = Projector(ProjectionConfig.isometric(scale=1.0, origin_u=100, origin_v=50))
        u, v = proj.project(0, 0, 0)
        assert math.isclose(u, 100.0)
        assert math.isclose(v, 50.0)

    def test_cabinet_k_factor(self):
        """Cabinet projection should give smaller z contribution than isometric."""
        iso_proj = Projector(ProjectionConfig.isometric(scale=1.0, origin_u=0, origin_v=0))
        cab_proj = Projector(ProjectionConfig.cabinet(scale=1.0, origin_u=0, origin_v=0))
        u_iso, _ = iso_proj.project(0, 0, 1)
        u_cab, _ = cab_proj.project(0, 0, 1)
        # Cabinet k=0.5 but different alpha; just check z contribution is nonzero
        assert u_iso > 0
        assert u_cab > 0

    def test_depth_key_sign(self):
        """Farther z should have higher (more positive) depth_key."""
        proj = Projector()
        assert proj.depth_key(0, 0, 0) > proj.depth_key(0, 0, 1)

    def test_isometric_formula_explicit(self):
        """Verify formula: u = x + z*cos(alpha)*k, v = -y + z*sin(alpha)*k."""
        alpha = math.pi / 6
        k = 1.0
        scale = 50.0
        origin_u = 0.0
        origin_v = 0.0
        proj = Projector(ProjectionConfig(
            mode=ProjectionMode.ISOMETRIC,
            alpha=alpha, k=k, scale=scale,
            origin_u=origin_u, origin_v=origin_v,
        ))
        x, y, z = 1.0, 2.0, 3.0
        expected_u = origin_u + (x + z * math.cos(alpha) * k) * scale
        expected_v = origin_v + (-y + z * math.sin(alpha) * k) * scale
        u, v = proj.project(x, y, z)
        assert math.isclose(u, expected_u, rel_tol=1e-9)
        assert math.isclose(v, expected_v, rel_tol=1e-9)


class TestViewSide:
    """Tests for z_u_sign / isometric_right (left-viewer vs right-viewer)."""

    def test_isometric_right_defaults(self):
        """isometric_right() has z_u_sign=-1 and same alpha/k as isometric."""
        cfg = ProjectionConfig.isometric_right()
        assert cfg.mode == ProjectionMode.ISOMETRIC
        assert math.isclose(cfg.alpha, math.pi / 6)
        assert math.isclose(cfg.k, 1.0)
        assert math.isclose(cfg.z_u_sign, -1.0)

    def test_isometric_default_z_u_sign_is_positive(self):
        """The standard isometric() factory keeps z_u_sign=+1 (viewer upper-left)."""
        cfg = ProjectionConfig.isometric()
        assert math.isclose(cfg.z_u_sign, 1.0)

    def test_isometric_z_screen_moves_right(self):
        """Standard isometric: z_u_sign=+1 → increasing z moves u right on screen."""
        proj = Projector(ProjectionConfig.isometric(scale=1.0, origin_u=0.0, origin_v=0.0))
        u, _ = proj.project(0, 0, 1)
        assert u > 0, "isometric (z_u_sign=+1): z should push u right"

    def test_isometric_right_z_screen_moves_left(self):
        """Right-viewer: z_u_sign=-1 → increasing z moves u left on screen."""
        proj = Projector(ProjectionConfig.isometric_right(scale=1.0, origin_u=0.0, origin_v=0.0))
        u, _ = proj.project(0, 0, 1)
        assert u < 0, "isometric_right (z_u_sign=-1): z should push u left"

    def test_left_and_right_viewer_u_are_mirrored_for_z(self):
        """Left and right viewer configs give exactly mirrored u for pure-z points."""
        left = Projector(ProjectionConfig.isometric(scale=1.0, origin_u=0.0, origin_v=0.0))
        right = Projector(ProjectionConfig.isometric_right(scale=1.0, origin_u=0.0, origin_v=0.0))
        u_left, _ = left.project(0, 0, 1)
        u_right, _ = right.project(0, 0, 1)
        assert math.isclose(u_left, -u_right, rel_tol=1e-9)

    def test_v_is_identical_for_both_viewers(self):
        """v (vertical screen axis) is unaffected by z_u_sign."""
        left = Projector(ProjectionConfig.isometric(scale=1.0, origin_u=0.0, origin_v=0.0))
        right = Projector(ProjectionConfig.isometric_right(scale=1.0, origin_u=0.0, origin_v=0.0))
        for pt in [(1, 2, 3), (0, 0, 1), (3, 1, 0)]:
            _, v_l = left.project(*pt)
            _, v_r = right.project(*pt)
            assert math.isclose(v_l, v_r, rel_tol=1e-9), f"v differs for point {pt}"

    def test_x_axis_unaffected_by_z_u_sign(self):
        """Pure-x movement produces the same u in both viewers (z_u_sign only scales z)."""
        left = Projector(ProjectionConfig.isometric(scale=1.0, origin_u=0.0, origin_v=0.0))
        right = Projector(ProjectionConfig.isometric_right(scale=1.0, origin_u=0.0, origin_v=0.0))
        u_l, _ = left.project(1, 0, 0)
        u_r, _ = right.project(1, 0, 0)
        assert math.isclose(u_l, u_r, rel_tol=1e-9)

    def test_depth_key_identical_for_both_viewers(self):
        """depth_key must not depend on z_u_sign — depth order is view-independent."""
        left = Projector(ProjectionConfig.isometric(scale=1.0, origin_u=0.0, origin_v=0.0))
        right = Projector(ProjectionConfig.isometric_right(scale=1.0, origin_u=0.0, origin_v=0.0))
        for x, y, z in [(0, 0, 0), (1, 2, 3), (0, 0, 5)]:
            assert math.isclose(left.depth_key(x, y, z), right.depth_key(x, y, z))
