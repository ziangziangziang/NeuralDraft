"""PyCairo rendering backend — produces PDF and PNG output."""

from __future__ import annotations

import math
import platform

try:
    import cairo
except ImportError as exc:
    raise ImportError(
        "The Cairo backend requires `pycairo`. Install it with:\n"
        "    pip install pycairo"
    ) from exc

from neuraldraft.core.canvas import Canvas


def _pick_unicode_font() -> str:
    """Return a system font with broad Unicode coverage for the current platform.

    Cairo's Toy font API does not perform glyph fallback, so characters outside
    the selected face (e.g. ▲▼↑ in Helvetica on macOS) render as empty boxes.
    Choosing a Unicode-complete face avoids the need for an external font file.
    """
    sys = platform.system()
    if sys == "Darwin":
        return "Arial Unicode MS"   # ships with every macOS since 10.5
    elif sys == "Linux":
        return "DejaVu Sans"        # present on virtually every Linux distro
    elif sys == "Windows":
        return "Segoe UI"           # ships with Vista+; covers arrows & shapes
    return "sans-serif"             # best-effort fallback


_UNICODE_FONT: str = _pick_unicode_font()


def _parse_hex_color(color: str) -> tuple[float, float, float]:
    """Convert a CSS hex color string to (r, g, b) floats in [0, 1]."""
    color = color.strip("#")
    if len(color) == 3:
        color = "".join(c * 2 for c in color)
    r = int(color[0:2], 16) / 255
    g = int(color[2:4], 16) / 255
    b = int(color[4:6], 16) / 255
    return r, g, b


class CairoCanvas(Canvas):
    """Renders NeuralDraft scenes using PyCairo.

    Supports PDF (vector) and PNG (raster) output.

    Args:
        width: Surface width in points (PDF) or pixels (PNG).
        height: Surface height in points (PDF) or pixels (PNG).
        output_format: ``"pdf"`` or ``"png"``.
    """

    def __init__(
        self,
        width: float = 800.0,
        height: float = 600.0,
        output_format: str = "pdf",
    ) -> None:
        self._width = width
        self._height = height
        self._format = output_format.lower()
        self._surface: cairo.Surface | None = None
        self._ctx: cairo.Context | None = None
        self._pending_path: str | None = None

        # Bounds tracking
        self._min_u = float("inf")
        self._min_v = float("inf")
        self._max_u = float("-inf")
        self._max_v = float("-inf")

    def _ensure_surface(self, path: str) -> cairo.Context:
        """Lazily create the surface the first time a draw call is made."""
        if self._ctx is not None:
            return self._ctx
        self._pending_path = path
        if self._format == "pdf":
            self._surface = cairo.PDFSurface(path, self._width, self._height)
        else:
            self._surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, int(self._width), int(self._height))
        self._ctx = cairo.Context(self._surface)
        # White background
        self._ctx.set_source_rgb(1, 1, 1)
        self._ctx.paint()
        return self._ctx

    # ------------------------------------------------------------------
    # Canvas interface
    # ------------------------------------------------------------------

    def draw_polygon(
        self,
        points: list[tuple[float, float]],
        fill: str,
        stroke: str,
        stroke_width: float = 1.0,
        opacity: float = 1.0,
        dash_array: str | None = None,
    ) -> None:
        # Surface is created lazily; we need a path to create it.
        # Defer creation to save() — buffer commands instead would be complex;
        # instead we require save() to be called with path first or accept a
        # dummy surface path.
        if self._ctx is None:
            return
        ctx = self._ctx
        ctx.save()
        ctx.set_line_width(stroke_width)
        if dash_array:
            dashes = [float(x) for x in dash_array.split()]
            ctx.set_dash(dashes)
        else:
            ctx.set_dash([])

        ctx.move_to(*points[0])
        for pt in points[1:]:
            ctx.line_to(*pt)
        ctx.close_path()

        if fill != "none":
            r, g, b = _parse_hex_color(fill)
            ctx.set_source_rgba(r, g, b, opacity)
            ctx.fill_preserve()

        r, g, b = _parse_hex_color(stroke)
        ctx.set_source_rgba(r, g, b, opacity)
        ctx.stroke()
        ctx.restore()
        self._expand_bounds(points)

    def draw_line(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
        stroke: str,
        stroke_width: float = 1.0,
        dash_array: str | None = None,
    ) -> None:
        if self._ctx is None:
            return
        ctx = self._ctx
        ctx.save()
        ctx.set_line_width(stroke_width)
        if dash_array:
            ctx.set_dash([float(x) for x in dash_array.split()])
        else:
            ctx.set_dash([])
        r, g, b = _parse_hex_color(stroke)
        ctx.set_source_rgb(r, g, b)
        ctx.move_to(*p1)
        ctx.line_to(*p2)
        ctx.stroke()
        ctx.restore()
        self._expand_bounds([p1, p2])

    def draw_text(
        self,
        text: str,
        u: float,
        v: float,
        font_size: float = 11.0,
        color: str = "#1a1a2e",
        anchor: str = "middle",
    ) -> None:
        if self._ctx is None:
            return
        ctx = self._ctx
        ctx.save()
        ctx.select_font_face(_UNICODE_FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        r, g, b = _parse_hex_color(color)
        ctx.set_source_rgb(r, g, b)
        ctx.set_font_size(font_size)
        extents = ctx.text_extents(text)
        if anchor == "middle":
            u -= extents.width / 2
        elif anchor == "end":
            u -= extents.width
        ctx.move_to(u, v + extents.height / 2)
        ctx.show_text(text)
        ctx.restore()

    def draw_text_projected(
        self,
        text: str,
        cx: float,
        cy: float,
        mat_a: float,
        mat_b: float,
        mat_c: float,
        mat_d: float,
        font_size: float = 11.0,
        color: str = "#888888",
        bold: bool = True,
    ) -> None:
        """Render text lying flat on a projected 3D face via Cairo matrix transform."""
        if self._ctx is None:
            return
        ctx = self._ctx
        ctx.save()
        # Apply the 2-D affine transform: maps local (0,0) → (cx, cy) in screen space
        mat = cairo.Matrix(mat_a, mat_b, mat_c, mat_d, cx, cy)
        ctx.transform(mat)
        r, g, b = _parse_hex_color(color)
        ctx.set_source_rgb(r, g, b)
        ctx.set_font_size(font_size)
        weight = cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL
        ctx.select_font_face(_UNICODE_FONT, cairo.FONT_SLANT_NORMAL, weight)
        label = text.replace("\n", " ")
        extents = ctx.text_extents(label)
        # Center the text at local origin (0, 0)
        ctx.move_to(-extents.width / 2 - extents.x_bearing, -extents.height / 2 - extents.y_bearing)
        ctx.show_text(label)
        ctx.restore()

    def draw_circle(
        self,
        cx: float,
        cy: float,
        r: float,
        fill: str = "#ffffff",
        stroke: str = "#2c3e50",
        stroke_width: float = 1.5,
    ) -> None:
        """Draw a filled circle (for billboarded OperatorNodes)."""
        if self._ctx is None:
            return
        ctx = self._ctx
        ctx.save()
        ctx.set_line_width(stroke_width)
        ctx.arc(cx, cy, r, 0, 2 * math.pi)
        if fill != "none":
            fr, fg, fb = _parse_hex_color(fill)
            ctx.set_source_rgb(fr, fg, fb)
            ctx.fill_preserve()
        sr, sg, sb = _parse_hex_color(stroke)
        ctx.set_source_rgb(sr, sg, sb)
        ctx.stroke()
        ctx.restore()
        self._expand_bounds([(cx - r, cy - r), (cx + r, cy + r)])

    def draw_arrow(
        self,
        points: list[tuple[float, float]],
        stroke: str = "#e74c3c",
        stroke_width: float = 1.5,
        dash_array: str | None = None,
    ) -> None:
        """Draw a Manhattan polyline with a filled triangle arrowhead at the last point."""
        if self._ctx is None or len(points) < 2:
            return
        ctx = self._ctx
        ctx.save()
        ctx.set_line_width(stroke_width)
        if dash_array:
            ctx.set_dash([float(x) for x in dash_array.split()])
        else:
            ctx.set_dash([])
        r, g, b = _parse_hex_color(stroke)
        ctx.set_source_rgb(r, g, b)
        ctx.move_to(*points[0])
        for pt in points[1:]:
            ctx.line_to(*pt)
        ctx.stroke()

        # Filled triangle arrowhead at last segment
        p_last = points[-1]
        p_prev = points[-2]
        dx = p_last[0] - p_prev[0]
        dy = p_last[1] - p_prev[1]
        dist = math.sqrt(dx * dx + dy * dy)
        if dist > 0:
            ux, uy = dx / dist, dy / dist
            px, py = -uy, ux
            arrow_len = 10.0
            arrow_half = 4.5
            tip_x, tip_y = p_last
            base_x = tip_x - ux * arrow_len
            base_y = tip_y - uy * arrow_len
            ctx.set_dash([])
            ctx.move_to(tip_x, tip_y)
            ctx.line_to(base_x + px * arrow_half, base_y + py * arrow_half)
            ctx.line_to(base_x - px * arrow_half, base_y - py * arrow_half)
            ctx.close_path()
            ctx.fill()
        ctx.restore()
        self._expand_bounds(points)

    def save(self, path: str) -> None:
        """Write the drawing to *path* (.pdf or .png)."""
        if self._ctx is None:
            # Nothing was drawn — create an empty surface.
            if path.endswith(".pdf"):
                surface = cairo.PDFSurface(path, self._width, self._height)
            else:
                surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, int(self._width), int(self._height))
            cairo.Context(surface).paint()
            surface.finish()
            return

        self._surface.flush()
        if self._format == "png":
            self._surface.write_to_png(path)
        else:
            self._surface.finish()

    def get_bounds(self) -> tuple[float, float, float, float]:
        if self._min_u == float("inf"):
            return (0.0, 0.0, self._width, self._height)
        return (self._min_u, self._min_v, self._max_u, self._max_v)

    def setup(self, path: str) -> None:
        """Create the backing surface targeting *path*.

        Must be called before any draw_* method when using CairoCanvas directly.
        """
        self._ensure_surface(path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _expand_bounds(self, points: list[tuple[float, float]]) -> None:
        for u, v in points:
            if u < self._min_u:
                self._min_u = u
            if v < self._min_v:
                self._min_v = v
            if u > self._max_u:
                self._max_u = u
            if v > self._max_v:
                self._max_v = v
