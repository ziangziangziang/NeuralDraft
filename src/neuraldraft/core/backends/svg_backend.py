"""SVG rendering backend using the `drawsvg` library."""

from __future__ import annotations

import math

try:
    import drawsvg as draw
except ImportError as exc:
    raise ImportError(
        "The SVG backend requires `drawsvg`. Install it with:\n"
        "    pip install drawsvg"
    ) from exc

from neuraldraft.core.canvas import Canvas


class SvgCanvas(Canvas):
    """Renders NeuralDraft scenes to SVG (and optionally PNG via rasterization).

    Args:
        width: Canvas width in pixels. If None, sized to content via :meth:`finalize`.
        height: Canvas height in pixels.
        padding: Extra whitespace added around the drawn content when auto-sizing.
    """

    def __init__(
        self,
        width: float = 800.0,
        height: float = 600.0,
        padding: float = 40.0,
    ) -> None:
        self._width = width
        self._height = height
        self._padding = padding
        self._drawing = draw.Drawing(width, height, origin=(0, 0))
        self._add_arrowhead_marker()

        # Track content bounds for get_bounds()
        self._min_u = float("inf")
        self._min_v = float("inf")
        self._max_u = float("-inf")
        self._max_v = float("-inf")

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
        if not points:
            return
        path = draw.Path(
            fill=fill if fill != "none" else "none",
            stroke=stroke,
            stroke_width=stroke_width,
            opacity=opacity,
            **({"stroke_dasharray": dash_array} if dash_array else {}),
        )
        path.M(*points[0])
        for pt in points[1:]:
            path.L(*pt)
        path.Z()
        self._drawing.append(path)
        self._expand_bounds(points)

    def draw_line(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
        stroke: str,
        stroke_width: float = 1.0,
        dash_array: str | None = None,
    ) -> None:
        line = draw.Line(
            *p1,
            *p2,
            stroke=stroke,
            stroke_width=stroke_width,
            fill="none",
            **({"stroke_dasharray": dash_array} if dash_array else {}),
        )
        self._drawing.append(line)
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
        t = draw.Text(
            text,
            font_size,
            u,
            v,
            fill=color,
            text_anchor=anchor,
            dominant_baseline="middle",
            font_family="sans-serif",
        )
        self._drawing.append(t)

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
        """Render text lying flat on a projected 3D face via SVG matrix transform."""
        label = text.replace("\n", " ")
        t = draw.Text(
            label,
            font_size,
            0,
            0,
            fill=color,
            text_anchor="middle",
            dominant_baseline="middle",
            font_family="sans-serif",
            font_weight="bold" if bold else "normal",
            transform=f"matrix({mat_a},{mat_b},{mat_c},{mat_d},{cx},{cy})",
        )
        self._drawing.append(t)
        # Approximate bounds: half the label width plus a small margin
        half_w = font_size * len(label) * 0.35
        half_h = font_size * 0.8
        self._expand_bounds([
            (cx - half_w, cy - half_h),
            (cx + half_w, cy + half_h),
        ])

    def draw_arrow(
        self,
        points: list[tuple[float, float]],
        stroke: str = "#e74c3c",
        stroke_width: float = 1.5,
        dash_array: str | None = None,
    ) -> None:
        """Draw a Manhattan polyline with a color-matching arrowhead at the last point."""
        if len(points) < 2:
            return
        path = draw.Path(
            stroke=stroke,
            stroke_width=stroke_width,
            fill="none",
            marker_end=self._arrow_marker,
            stroke_linejoin="round",
            stroke_linecap="round",
            **({"stroke_dasharray": dash_array} if dash_array else {}),
        )
        path.M(*points[0])
        for pt in points[1:]:
            path.L(*pt)
        self._drawing.append(path)
        self._expand_bounds(points)

    def draw_circle(
        self,
        cx: float,
        cy: float,
        r: float,
        fill: str = "#ffffff",
        stroke: str = "#2c3e50",
        stroke_width: float = 1.5,
    ) -> None:
        """Draw a filled circle in screen space (for billboarded OperatorNodes)."""
        circle = draw.Circle(cx, cy, r, fill=fill, stroke=stroke, stroke_width=stroke_width)
        self._drawing.append(circle)
        self._expand_bounds([(cx - r, cy - r), (cx + r, cy + r)])

    def save(self, path: str) -> None:
        """Save drawing to *path*.  Extension determines format: .svg or .png."""
        if path.endswith(".png"):
            self._drawing.save_png(path)
        else:
            self._drawing.save_svg(path)

    def get_svg_string(self) -> str:
        """Return the SVG document as a string."""
        return self._drawing.as_svg()

    def get_bounds(self) -> tuple[float, float, float, float]:
        if self._min_u == float("inf"):
            return (0.0, 0.0, self._width, self._height)
        p = self._padding
        return (self._min_u - p, self._min_v - p, self._max_u + p, self._max_v + p)

    def set_viewbox(self, min_u: float, min_v: float, width: float, height: float) -> None:
        """Set the SVG viewBox so the final output fits exactly to content."""
        self._drawing.viewBox = f"{min_u} {min_v} {width} {height}"
        self._drawing.width = width
        self._drawing.height = height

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

    def _add_arrowhead_marker(self) -> None:
        """Define a reusable SVG arrowhead marker that inherits the line's stroke color."""
        marker = draw.Marker(-0.1, -0.5, 0.9, 0.5, scale=8, orient="auto", id="arrowhead")
        # context-stroke inherits the stroke color of the element referencing this marker
        marker.append(draw.Lines(0, -0.5, 1, 0, 0, 0.5, fill="context-stroke", close=True))
        self._drawing.append(marker)
        self._arrow_marker = marker
