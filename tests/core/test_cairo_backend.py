"""Tests for the Cairo backend (PDF and PNG output)."""

import os
import tempfile
import pytest
from neuraldraft.core.backends.cairo_backend import CairoCanvas
from neuraldraft.core.primitives import Cuboid, Scene, StyleSpec


def _render_simple_scene(canvas: CairoCanvas) -> None:
    spec = StyleSpec(face_color="#a8c8e8", edge_color="#2c3e50")
    c = Cuboid(label="Test", x=0, y=0, z=0, w=2, h=1, d=1, style=spec)
    from neuraldraft.core.projection import ProjectionConfig, Projector
    from neuraldraft.core.renderer import Renderer
    proj = Projector(ProjectionConfig.isometric(scale=50, origin_u=200, origin_v=150))
    scene = Scene()
    scene.add(c)
    renderer = Renderer(canvas, proj)
    renderer.render(scene)


class TestCairoCanvasPNG:
    def test_renders_to_png(self):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            path = f.name
        try:
            canvas = CairoCanvas(width=400, height=300, output_format="png")
            canvas.setup(path)
            _render_simple_scene(canvas)
            canvas.save(path)
            assert os.path.exists(path)
            assert os.path.getsize(path) > 0
        finally:
            os.unlink(path)

    def test_empty_canvas_saves(self):
        """A canvas with no draw calls should still produce a valid file."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            path = f.name
        try:
            canvas = CairoCanvas(width=100, height=100, output_format="png")
            canvas.setup(path)
            canvas.save(path)
            assert os.path.exists(path)
            assert os.path.getsize(path) > 0
        finally:
            os.unlink(path)

    def test_draw_polygon(self):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            path = f.name
        try:
            canvas = CairoCanvas(width=200, height=200, output_format="png")
            canvas.setup(path)
            canvas.draw_polygon(
                [(10, 10), (100, 10), (100, 100), (10, 100)],
                fill="#ff0000",
                stroke="#000000",
            )
            canvas.save(path)
            assert os.path.getsize(path) > 0
        finally:
            os.unlink(path)

    def test_draw_line(self):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            path = f.name
        try:
            canvas = CairoCanvas(width=200, height=200, output_format="png")
            canvas.setup(path)
            canvas.draw_line((0, 0), (100, 100), stroke="#000000")
            canvas.save(path)
            assert os.path.getsize(path) > 0
        finally:
            os.unlink(path)

    def test_draw_text(self):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            path = f.name
        try:
            canvas = CairoCanvas(width=200, height=200, output_format="png")
            canvas.setup(path)
            canvas.draw_text("Hello", 100, 100, font_size=14)
            canvas.save(path)
            assert os.path.getsize(path) > 0
        finally:
            os.unlink(path)

    def test_get_bounds_after_draw(self):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            path = f.name
        try:
            canvas = CairoCanvas(width=400, height=300, output_format="png")
            canvas.setup(path)
            canvas.draw_line((50, 50), (200, 150), stroke="#000")
            canvas.save(path)
            min_u, min_v, max_u, max_v = canvas.get_bounds()
            assert max_u > min_u
            assert max_v > min_v
        finally:
            os.unlink(path)


class TestCairoCanvasPDF:
    def test_renders_to_pdf(self):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            path = f.name
        try:
            canvas = CairoCanvas(width=400, height=300, output_format="pdf")
            canvas.setup(path)
            _render_simple_scene(canvas)
            canvas.save(path)
            assert os.path.exists(path)
            assert os.path.getsize(path) > 0
            with open(path, "rb") as f:
                header = f.read(4)
            assert header == b"%PDF"
        finally:
            os.unlink(path)
