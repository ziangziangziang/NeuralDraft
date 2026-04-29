"""End-to-end tests for the public Visualizer API."""

import os
import tempfile
import pytest

from neuraldraft.api import Visualizer
from neuraldraft.ingestors.graph import Edge, LogicalGraph, Node, NodeType


def _two_node_graph() -> LogicalGraph:
    g = LogicalGraph()
    g.add_node(Node(id="input", type=NodeType.EMBEDDING, label="Input"))
    g.add_node(Node(id="output", type=NodeType.OUTPUT_HEAD, label="Output"))
    g.add_edge(Edge(src="input", dst="output"))
    return g


class TestVisualizer:
    def test_save_svg(self):
        g = _two_node_graph()
        viz = Visualizer(style="paper_isometric", backend="svg")
        viz.draw_macro(g, abbreviate_layers=False)
        with tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as f:
            path = f.name
        try:
            abs_path = viz.save(path)
            assert os.path.exists(abs_path)
            assert os.path.getsize(abs_path) > 0
            # Verify it's valid SVG
            with open(abs_path, "r") as f:
                content = f.read()
            assert "<svg" in content
        finally:
            os.unlink(path)

    def test_save_raises_without_draw(self):
        viz = Visualizer()
        with tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as f:
            path = f.name
        try:
            with pytest.raises(RuntimeError):
                viz.save(path)
        finally:
            os.unlink(path)

    def test_scene_property_after_draw(self):
        g = _two_node_graph()
        viz = Visualizer()
        assert viz.scene is None
        viz.draw_macro(g, abbreviate_layers=False)
        assert viz.scene is not None

    def test_draw_macro_chaining(self):
        g = _two_node_graph()
        viz = Visualizer()
        result = viz.draw_macro(g)
        assert result is viz

    def test_dark_style(self):
        g = _two_node_graph()
        viz = Visualizer(style="dark_isometric")
        viz.draw_macro(g, abbreviate_layers=False)
        assert viz.scene is not None

    def test_cabinet_projection(self):
        g = _two_node_graph()
        viz = Visualizer(projection="cabinet")
        viz.draw_macro(g, abbreviate_layers=False)
        with tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as f:
            path = f.name
        try:
            abs_path = viz.save(path)
            assert os.path.exists(abs_path)
        finally:
            os.unlink(path)

    def test_micro_view(self):
        from neuraldraft.ingestors.hf_config import from_config_dict
        graph = from_config_dict({"model_type": "gpt2", "n_layer": 12, "n_embd": 768, "n_head": 12})
        viz = Visualizer()
        viz.draw_micro(graph, node_id="transformer_block")
        assert viz.scene is not None
        assert len(viz.scene.primitives) > 0


class TestSkillWrapper:
    def test_valid_description_source(self):
        from neuraldraft.skill import run_skill
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as f:
            path = f.name
        try:
            result = run_skill({
                "model_source": "4-layer transformer",
                "source_type": "description",
                "output_path": path,
                "style": "paper_isometric",
            })
            assert result["status"] == "ok"
            assert os.path.exists(result["output_path"])
        finally:
            if os.path.exists(path):
                os.unlink(path)

    def test_invalid_source_type(self):
        from neuraldraft.skill import run_skill
        result = run_skill({
            "model_source": "something",
            "source_type": "invalid_type",
            "output_path": "out.svg",
        })
        assert result["status"] == "error"
        assert "source_type" in result["error"].lower()

    def test_invalid_extension(self):
        from neuraldraft.skill import run_skill
        result = run_skill({
            "model_source": "something",
            "source_type": "description",
            "output_path": "out.exe",
        })
        assert result["status"] == "error"

    def test_empty_model_source(self):
        from neuraldraft.skill import run_skill
        result = run_skill({
            "model_source": "",
            "source_type": "description",
            "output_path": "out.svg",
        })
        assert result["status"] == "error"


class TestViewSide:
    """Tests for the view_side parameter and its effect on rendered SVG output."""

    def _transformer_graph(self):
        from neuraldraft.ingestors.hf_config import from_config_dict
        return from_config_dict({
            "model_type": "gpt2",
            "n_layer": 2,
            "n_embd": 128,
            "n_head": 2,
        })

    def test_view_side_left_produces_valid_svg(self):
        g = self._transformer_graph()
        viz = Visualizer(style="paper_isometric", view_side="left")
        viz.draw_macro(g, template="transformer")
        with tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as f:
            path = f.name
        try:
            viz.save(path)
            content = open(path).read()
            assert "<svg" in content
        finally:
            os.unlink(path)

    def test_view_side_right_produces_valid_svg(self):
        g = self._transformer_graph()
        viz = Visualizer(style="paper_isometric", view_side="right")
        viz.draw_macro(g, template="transformer")
        with tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as f:
            path = f.name
        try:
            viz.save(path)
            content = open(path).read()
            assert "<svg" in content
        finally:
            os.unlink(path)

    def test_left_and_right_views_differ(self):
        """The two view angles must produce different polygon coordinates."""
        g = self._transformer_graph()

        def render_svg(side: str) -> str:
            viz = Visualizer(style="paper_isometric", view_side=side)
            viz.draw_macro(g, template="transformer")
            with tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as f:
                path = f.name
            try:
                viz.save(path)
                return open(path).read()
            finally:
                os.unlink(path)

        svg_left = render_svg("left")
        svg_right = render_svg("right")
        assert svg_left != svg_right, "Left and right views should produce different SVG output"

    def test_default_view_side_is_left(self):
        """Visualizer() with no view_side should behave identically to view_side='left'."""
        g = self._transformer_graph()

        def render_svg(viz: Visualizer) -> str:
            viz.draw_macro(g, template="transformer")
            with tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as f:
                path = f.name
            try:
                viz.save(path)
                return open(path).read()
            finally:
                os.unlink(path)

        svg_default = render_svg(Visualizer(style="paper_isometric"))
        svg_explicit_left = render_svg(Visualizer(style="paper_isometric", view_side="left"))
        assert svg_default == svg_explicit_left

    def test_view_side_left_via_low_level_projector(self):
        """Viewer-left (isometric) exposes LEFT face; viewer-right (isometric_right) exposes RIGHT face."""
        from neuraldraft.core.backends.svg_backend import SvgCanvas
        from neuraldraft.core.primitives import Cuboid, Scene
        from neuraldraft.core.projection import ProjectionConfig, Projector
        from neuraldraft.core.renderer import Renderer

        block = Cuboid("test", x=0, y=0, z=0, w=2, h=1, d=1)
        scene = Scene(primitives=[block])

        def render_with(cfg) -> str:
            canvas = SvgCanvas(width=400, height=300)
            Renderer(canvas, Projector(cfg)).render(scene)
            with tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as f:
                path = f.name
            try:
                canvas.save(path)
                return open(path).read()
            finally:
                os.unlink(path)

        # Viewer-left: standard isometric, LEFT face (x=0) exposed
        svg_left = render_with(ProjectionConfig.isometric(scale=60, origin_u=200, origin_v=150))
        # Viewer-right: isometric_right, RIGHT face (x=w) exposed
        svg_right = render_with(ProjectionConfig.isometric_right(scale=60, origin_u=200, origin_v=150))
        assert svg_left != svg_right
