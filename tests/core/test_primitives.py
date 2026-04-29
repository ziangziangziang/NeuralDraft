"""Tests for Scene primitives."""

import pytest
from neuraldraft.core.primitives import (
    Bracket,
    CompoundBlock,
    Cuboid,
    Cylinder,
    FlowArrow,
    GhostBlock,
    OperatorNode,
    Scene,
    Shape,
    Stack,
    StyleSpec,
    TextAnnotation,
    Trapezoid,
)


class TestCuboid:
    def test_corners_count(self):
        c = Cuboid("test", x=0, y=0, z=0, w=2, h=1, d=1)
        assert len(c.corners()) == 8

    def test_centroid(self):
        c = Cuboid("test", x=0, y=0, z=0, w=2, h=2, d=2)
        cx, cy, cz = c.centroid()
        assert cx == 1.0
        assert cy == 1.0
        assert cz == 1.0

    def test_centroid_offset(self):
        c = Cuboid("test", x=4, y=2, z=3, w=2, h=4, d=6)
        cx, cy, cz = c.centroid()
        assert cx == 5.0
        assert cy == 4.0
        assert cz == 6.0

    def test_default_style(self):
        c = Cuboid("test")
        assert c.style.face_color == "#a8c8e8"

    def test_custom_style(self):
        spec = StyleSpec(face_color="#ff0000")
        c = Cuboid("test", style=spec)
        assert c.style.face_color == "#ff0000"


class TestGhostBlock:
    def test_centroid(self):
        g = GhostBlock("ghost", x=1, y=2, z=3, w=2, h=2, d=2)
        assert g.centroid() == (2.0, 3.0, 4.0)

    def test_default_opacity(self):
        g = GhostBlock("ghost")
        assert g.style.opacity < 1.0


class TestStack:
    def test_count_label(self):
        base = Cuboid("block")
        s = Stack(block=base, repeat_n=32)
        assert "32" in s.count_label

    def test_expanded_blocks_front_is_cuboid(self):
        base = Cuboid("block", id="blk")
        s = Stack(block=base, repeat_n=5, visible_copies=3)
        expanded = s.expanded_blocks()
        assert isinstance(expanded[-1], Cuboid)

    def test_expanded_blocks_back_are_ghosts(self):
        base = Cuboid("block")
        s = Stack(block=base, repeat_n=5, visible_copies=3)
        expanded = s.expanded_blocks()
        # All but last should be ghosts
        for block in expanded[:-1]:
            assert isinstance(block, GhostBlock)

    def test_expanded_blocks_length(self):
        base = Cuboid("block")
        s = Stack(block=base, repeat_n=3, visible_copies=3)
        assert len(s.expanded_blocks()) == 3

    def test_custom_label_format(self):
        base = Cuboid("block")
        s = Stack(block=base, repeat_n=12, label_format="N={n}")
        assert s.count_label == "N=12"


class TestScene:
    def test_add_and_retrieve(self):
        scene = Scene()
        c = Cuboid("c1", id="c1")
        scene.add(c)
        assert scene.get_by_id("c1") is c

    def test_cuboids_filters(self):
        scene = Scene()
        scene.add(Cuboid("a", id="a"))
        scene.add(GhostBlock("g", id="g"))
        scene.add(FlowArrow(src_id="a", dst_id="g"))
        assert len(scene.cuboids()) == 1

    def test_arrows_filters(self):
        scene = Scene()
        scene.add(Cuboid("a", id="a"))
        scene.add(FlowArrow(src_id="a", dst_id="a"))
        assert len(scene.arrows()) == 1

    def test_chaining(self):
        scene = Scene()
        result = scene.add(Cuboid("x")).add(Cuboid("y"))
        assert result is scene
        assert len(scene.primitives) == 2


class TestTransparency:
    """Verify that partially-transparent Cuboids render all 6 faces
    while opaque blocks render only 3."""

    def _render_single_cuboid(self, opacity: float, z_u_sign: float = 1.0) -> str:
        """Render one Cuboid and return the raw SVG string."""
        import tempfile, os
        from neuraldraft.core.backends.svg_backend import SvgCanvas
        from neuraldraft.core.primitives import Cuboid, Scene, StyleSpec
        from neuraldraft.core.projection import ProjectionConfig, Projector
        from neuraldraft.core.renderer import Renderer

        block = Cuboid("T", x=0, y=0, z=0, w=2, h=1, d=1,
                       style=StyleSpec(opacity=opacity))
        scene = Scene(primitives=[block])
        cfg = ProjectionConfig(
            mode=ProjectionConfig.isometric().mode,
            alpha=ProjectionConfig.isometric().alpha,
            k=1.0, scale=60.0, origin_u=200.0, origin_v=150.0,
            z_u_sign=z_u_sign,
        )
        canvas = SvgCanvas(width=400, height=300)
        Renderer(canvas, Projector(cfg)).render(scene)
        with tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as f:
            path = f.name
        try:
            canvas.save(path)
            return open(path).read()
        finally:
            os.unlink(path)

    def _polygon_count(self, svg: str) -> int:
        """Count drawn face polygons (paths that have an opacity attribute).

        The SVG backend also emits one <path> for the arrowhead marker
        definition; that element uses fill="context-stroke" and has no
        opacity attribute, so counting 'opacity=' reliably isolates the
        actual geometry paths.
        """
        return svg.count("opacity=")

    def test_opaque_block_renders_3_faces(self):
        svg = self._render_single_cuboid(opacity=1.0)
        assert self._polygon_count(svg) == 3

    def test_fully_transparent_block_renders_6_faces(self):
        svg = self._render_single_cuboid(opacity=0.0)
        assert self._polygon_count(svg) == 6

    def test_half_transparent_block_renders_6_faces(self):
        svg = self._render_single_cuboid(opacity=0.5)
        assert self._polygon_count(svg) == 6

    def test_near_opaque_block_renders_3_faces(self):
        """opacity=0.99 is at the threshold — treated as opaque."""
        svg = self._render_single_cuboid(opacity=0.99)
        assert self._polygon_count(svg) == 3

    def test_just_below_threshold_renders_6_faces(self):
        """opacity=0.98 is below threshold — back faces revealed."""
        svg = self._render_single_cuboid(opacity=0.98)
        assert self._polygon_count(svg) == 6

    def test_transparent_has_more_polygons_than_opaque(self):
        svg_opaque = self._render_single_cuboid(opacity=1.0)
        svg_transparent = self._render_single_cuboid(opacity=0.4)
        assert self._polygon_count(svg_transparent) > self._polygon_count(svg_opaque)

    def test_both_viewer_sides_render_6_faces_when_transparent(self):
        """Back-face expansion must work for both z_u_sign values."""
        for sign in (1.0, -1.0):
            svg = self._render_single_cuboid(opacity=0.5, z_u_sign=sign)
            assert self._polygon_count(svg) == 6, f"z_u_sign={sign} should give 6 faces"


class TestShapeABC:
    """Verify that all concrete shapes implement the Shape protocol."""

    def test_cuboid_is_shape(self):
        assert isinstance(Cuboid("test"), Shape)

    def test_ghostblock_is_shape(self):
        assert isinstance(GhostBlock("test"), Shape)

    def test_operator_is_shape(self):
        assert isinstance(OperatorNode("⊕"), Shape)

    def test_cuboid_anchors_has_required_keys(self):
        c = Cuboid("A", x=1, y=2, z=3, w=4, h=5, d=6)
        a = c.anchors()
        for key in ("in", "out", "center", "top", "bottom"):
            assert key in a, f"missing anchor '{key}'"

    def test_cuboid_in_out_positions(self):
        c = Cuboid("A", x=0, y=0, z=0, w=4, h=2, d=2)
        a = c.anchors()
        # "in" is left face centre
        assert a["in"] == (0.0, 1.0, 1.0)
        # "out" is right face centre
        assert a["out"] == (4.0, 1.0, 1.0)

    def test_ghostblock_anchors_match_cuboid(self):
        g = GhostBlock("G", x=1, y=2, z=3, w=4, h=5, d=6)
        c = Cuboid("C", x=1, y=2, z=3, w=4, h=5, d=6)
        assert g.anchors() == c.anchors()

    def test_operator_anchors_collapse_to_point(self):
        op = OperatorNode("⊕", x=5, y=3, z=1)
        a = op.anchors()
        for key in ("in", "out", "center"):
            assert a[key] == (5.0, 3.0, 1.0)

    def test_cuboid_bounding_box(self):
        c = Cuboid("A", x=1, y=2, z=3, w=4, h=5, d=6)
        mn, mx = c.bounding_box()
        assert mn == (1, 2, 3)
        assert mx == (5, 7, 9)

    def test_stack_bounding_box_encloses_all(self):
        base = Cuboid("B", x=0, y=0, z=0, w=2, h=1, d=1, id="b")
        s = Stack(block=base, repeat_n=5, visible_copies=3, offset_x=0.1, offset_y=0.1)
        mn, mx = s.bounding_box()
        # min should be shifted left/down by 2 ghost copies × 0.1
        assert mn[0] < 0
        assert mn[1] < 0
        assert mx[0] == 2.0
        assert mx[1] == 1.0

    def test_flow_arrow_anchors_default(self):
        arrow = FlowArrow(src_id="a", dst_id="b")
        assert arrow.src_anchor == "out"
        assert arrow.dst_anchor == "in"

    def test_flow_arrow_custom_anchors(self):
        arrow = FlowArrow(src_id="a", dst_id="b", src_anchor="top", dst_anchor="bottom")
        assert arrow.src_anchor == "top"
        assert arrow.dst_anchor == "bottom"

    def test_text_annotation_bounding_box(self):
        ann = TextAnnotation("hello", x=5, y=3, z=1)
        mn, mx = ann.bounding_box()
        assert mn[0] < 5 and mx[0] > 5


class TestTrapezoid:
    def test_is_shape(self):
        assert isinstance(Trapezoid("T"), Shape)

    def test_corners_count(self):
        t = Trapezoid("T", x=0, y=0, z=0, w=2, h_in=1.5, h_out=0.8, d=1)
        assert len(t.corners()) == 8

    def test_corners_left_right_heights(self):
        t = Trapezoid("T", x=0, y=0, z=0, w=4, h_in=3.0, h_out=1.0, d=2)
        c = t.corners()
        # Index 4 = top-back-left should have y = h_in
        assert c[4][1] == 3.0
        # Index 5 = top-back-right should have y = h_out
        assert c[5][1] == 1.0

    def test_degenerates_to_cuboid_when_equal(self):
        """When h_in == h_out, Trapezoid corners match Cuboid corners."""
        t = Trapezoid("T", x=1, y=2, z=3, w=4, h_in=5.0, h_out=5.0, d=6)
        c = Cuboid("C", x=1, y=2, z=3, w=4, h=5, d=6)
        assert t.corners() == c.corners()

    def test_anchors_in_out(self):
        t = Trapezoid("T", x=0, y=0, z=0, w=4, h_in=2.0, h_out=1.0, d=2)
        a = t.anchors()
        # "in" is at left face mid-height = h_in / 2
        assert a["in"] == (0.0, 1.0, 1.0)
        # "out" is at right face mid-height = h_out / 2
        assert a["out"] == (4.0, 0.5, 1.0)

    def test_bounding_box_uses_max_height(self):
        t = Trapezoid("T", x=1, y=2, z=3, w=4, h_in=5.0, h_out=2.0, d=6)
        mn, mx = t.bounding_box()
        assert mn == (1, 2, 3)
        assert mx == (5, 7, 9)  # y max = 2 + max(5, 2) = 7

    def test_centroid(self):
        t = Trapezoid("T", x=0, y=0, z=0, w=4, h_in=2.0, h_out=2.0, d=2)
        cx, cy, cz = t.centroid()
        assert cx == 2.0
        assert cy == 1.0
        assert cz == 1.0


class TestCylinder:
    def test_is_shape(self):
        assert isinstance(Cylinder("C"), Shape)

    def test_centroid(self):
        c = Cylinder("C", x=5, y=2, z=3, r=1, h=4)
        assert c.centroid() == (5.0, 4.0, 3.0)

    def test_anchors_in_out(self):
        c = Cylinder("C", x=0, y=0, z=0, r=1, h=2)
        a = c.anchors()
        assert a["in"] == (-1.0, 1.0, 0.0)
        assert a["out"] == (1.0, 1.0, 0.0)
        assert a["top"] == (0.0, 2.0, 0.0)
        assert a["bottom"] == (0.0, 0.0, 0.0)

    def test_bounding_box(self):
        c = Cylinder("C", x=5, y=2, z=3, r=1, h=4)
        mn, mx = c.bounding_box()
        assert mn == (4, 2, 2)
        assert mx == (6, 6, 4)


class TestBracket:
    def test_centroid_is_midpoint(self):
        b = Bracket("Label", x1=0, y1=0, z1=0, x2=0, y2=4, z2=0)
        assert b.centroid() == (0.0, 2.0, 0.0)

    def test_bounding_box_covers_both_points(self):
        b = Bracket("L", x1=1, y1=2, z1=3, x2=4, y2=5, z2=6)
        mn, mx = b.bounding_box()
        assert mn[0] < 1 and mn[1] < 2 and mn[2] < 3
        assert mx[0] > 4 and mx[1] > 5 and mx[2] > 6

    def test_side_values(self):
        b = Bracket("L", side="left")
        assert b.side == "left"
        b2 = Bracket("R")
        assert b2.side == "right"


class TestRenderNewShapes:
    """Verify that Cylinder, Trapezoid, and Bracket render to SVG without errors."""

    def _render_scene(self, scene: Scene) -> str:
        import tempfile, os
        from neuraldraft.core.backends.svg_backend import SvgCanvas
        from neuraldraft.core.projection import ProjectionConfig, Projector
        from neuraldraft.core.renderer import Renderer

        cfg = ProjectionConfig.isometric(scale=60.0, origin_u=400.0, origin_v=300.0)
        canvas = SvgCanvas(width=800, height=600)
        Renderer(canvas, Projector(cfg)).render(scene)
        with tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as f:
            path = f.name
        try:
            canvas.save(path)
            return open(path).read()
        finally:
            os.unlink(path)

    def test_trapezoid_renders(self):
        scene = Scene()
        scene.add(Trapezoid("Proj", x=0, y=0, z=0, w=2, h_in=1.5, h_out=0.8, d=1, id="t"))
        svg = self._render_scene(scene)
        assert "<svg" in svg

    def test_cylinder_renders(self):
        scene = Scene()
        scene.add(Cylinder("Embed", x=2, y=0, z=1, r=0.8, h=1.0, id="c"))
        svg = self._render_scene(scene)
        assert "<svg" in svg

    def test_bracket_renders(self):
        scene = Scene()
        scene.add(Cuboid("A", x=0, y=0, z=0, w=2, h=1, d=1, id="a"))
        scene.add(Cuboid("B", x=0, y=2, z=0, w=2, h=1, d=1, id="b"))
        scene.add(Bracket("Group", x1=2.5, y1=0.5, z1=0.5, x2=2.5, y2=2.5, z2=0.5))
        svg = self._render_scene(scene)
        assert "Group" in svg

    def test_arrow_between_trapezoid_and_cuboid(self):
        scene = Scene()
        scene.add(Trapezoid("T", x=0, y=0, z=0, w=2, h_in=1.5, h_out=1.0, d=1, id="t"))
        scene.add(Cuboid("C", x=4, y=0, z=0, w=2, h=1, d=1, id="c"))
        scene.add(FlowArrow(src_id="t", dst_id="c"))
        svg = self._render_scene(scene)
        assert "<svg" in svg

    def test_arrow_between_cylinder_and_cuboid(self):
        scene = Scene()
        scene.add(Cylinder("Cyl", x=1, y=0, z=0.5, r=0.8, h=1.0, id="cyl"))
        scene.add(Cuboid("C", x=4, y=0, z=0, w=2, h=1, d=1, id="c"))
        scene.add(FlowArrow(src_id="cyl", dst_id="c"))
        svg = self._render_scene(scene)
        assert "<svg" in svg


class TestCompoundBlock:
    def test_is_shape(self):
        cb = CompoundBlock(label="Block", children=[
            Cuboid("A", x=0, y=0, z=0, w=2, h=1, d=1),
        ])
        assert isinstance(cb, Shape)

    def test_bounding_box_encloses_children(self):
        cb = CompoundBlock(label="CB", padding=0.2, children=[
            Cuboid("A", x=0, y=0, z=0, w=2, h=1, d=1),
            Cuboid("B", x=0, y=1.5, z=0, w=2, h=1, d=1),
        ])
        mn, mx = cb.bounding_box()
        assert mn[0] < 0         # padding extends past x=0
        assert mn[1] < 0         # padding extends past y=0
        assert mx[0] > 2         # past right edge
        assert mx[1] > 2.5       # past top of B at y=2.5

    def test_anchors_follow_bbox(self):
        cb = CompoundBlock(label="CB", padding=0.0, children=[
            Cuboid("A", x=0, y=0, z=0, w=4, h=2, d=2),
        ])
        a = cb.anchors()
        assert a["in"][0] == 0.0   # left face
        assert a["out"][0] == 4.0  # right face

    def test_centroid_is_center_of_bbox(self):
        cb = CompoundBlock(label="CB", padding=0.0, children=[
            Cuboid("A", x=0, y=0, z=0, w=4, h=2, d=2),
        ])
        cx, cy, cz = cb.centroid()
        assert cx == 2.0
        assert cy == 1.0
        assert cz == 1.0

    def test_outline_cuboid_matches_bbox(self):
        cb = CompoundBlock(label="CB", padding=0.1, children=[
            Cuboid("A", x=1, y=2, z=3, w=4, h=5, d=6),
        ])
        outline = cb.outline_cuboid()
        assert outline.x == pytest.approx(1 - 0.1)
        assert outline.w == pytest.approx(4 + 0.2)
        assert outline.label == "CB"

    def test_expanded_primitives_includes_outline(self):
        cb = CompoundBlock(label="CB", show_outline=True, children=[
            Cuboid("A", x=0, y=0, z=0, w=2, h=1, d=1, id="a"),
        ])
        expanded = cb.expanded_primitives()
        assert isinstance(expanded[0], GhostBlock)  # outline first
        assert isinstance(expanded[1], Cuboid)

    def test_expanded_primitives_no_outline(self):
        cb = CompoundBlock(label="CB", show_outline=False, children=[
            Cuboid("A", x=0, y=0, z=0, w=2, h=1, d=1, id="a"),
        ])
        expanded = cb.expanded_primitives()
        assert len(expanded) == 1
        assert isinstance(expanded[0], Cuboid)

    def test_internal_arrows_expand(self):
        cb = CompoundBlock(label="CB", children=[
            Cuboid("A", x=0, y=0, z=0, w=2, h=1, d=1, id="a"),
            Cuboid("B", x=0, y=1.5, z=0, w=2, h=1, d=1, id="b"),
            FlowArrow(src_id="a", dst_id="b"),
        ])
        expanded = cb.expanded_primitives()
        arrows = [p for p in expanded if isinstance(p, FlowArrow)]
        assert len(arrows) == 1

    def test_scene_get_by_id_inside_compound(self):
        cb = CompoundBlock(label="CB", id="cb", children=[
            Cuboid("inner", x=0, y=0, z=0, w=2, h=1, d=1, id="inner"),
        ])
        scene = Scene()
        scene.add(cb)
        assert scene.get_by_id("cb") is cb
        assert scene.get_by_id("inner") is not None

    def test_empty_compound_has_default_bbox(self):
        cb = CompoundBlock(label="Empty", children=[])
        mn, mx = cb._children_bbox()
        assert mn == (0.0, 0.0, 0.0)


class TestCompoundBlockRendering:
    """Verify that CompoundBlock renders to SVG."""

    def _render_scene(self, scene: Scene) -> str:
        import tempfile, os
        from neuraldraft.core.backends.svg_backend import SvgCanvas
        from neuraldraft.core.projection import ProjectionConfig, Projector
        from neuraldraft.core.renderer import Renderer

        cfg = ProjectionConfig.isometric(scale=60.0, origin_u=400.0, origin_v=300.0)
        canvas = SvgCanvas(width=800, height=600)
        Renderer(canvas, Projector(cfg)).render(scene)
        with tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as f:
            path = f.name
        try:
            canvas.save(path)
            return open(path).read()
        finally:
            os.unlink(path)

    def test_compound_renders(self):
        cb = CompoundBlock(label="TF Block", id="tfb", children=[
            Cuboid("LN", x=0, y=0, z=0, w=2, h=0.6, d=1, id="ln"),
            Cuboid("Attn", x=0, y=1.0, z=0, w=2, h=0.8, d=1, id="attn"),
            Cuboid("MLP", x=0, y=2.2, z=0, w=2, h=0.6, d=1, id="mlp"),
            FlowArrow(src_id="ln", dst_id="attn"),
            FlowArrow(src_id="attn", dst_id="mlp"),
        ])
        scene = Scene()
        scene.add(cb)
        svg = self._render_scene(scene)
        assert "<svg" in svg

    def test_arrow_to_compound_block(self):
        """External arrow targets the CompoundBlock as a whole."""
        scene = Scene()
        scene.add(Cuboid("Input", x=-4, y=0, z=0, w=2, h=1, d=1, id="inp"))
        cb = CompoundBlock(label="TF Block", id="tfb", children=[
            Cuboid("Attn", x=0, y=0, z=0, w=2, h=1, d=1, id="attn_inner"),
        ])
        scene.add(cb)
        scene.add(FlowArrow(src_id="inp", dst_id="tfb"))
        svg = self._render_scene(scene)
        assert "<svg" in svg
