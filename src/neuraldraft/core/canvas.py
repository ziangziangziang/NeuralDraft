"""Abstract canvas interface for NeuralDraft drawing backends.

All rendering backends (SVG, Cairo) must implement the :class:`Canvas` ABC.
The :class:`~neuraldraft.core.renderer.Renderer` calls only methods of this
interface — it has no knowledge of the underlying file format.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class Canvas(ABC):
    """Backend-agnostic drawing surface.

    Coordinate system: (u, v) with u pointing right and v pointing **down**
    (standard screen/SVG convention).  The 3D→2D projection already handles
    the flip from 3D y-up to 2D v-down.
    """

    # ------------------------------------------------------------------
    # Drawing primitives — must be implemented by every backend
    # ------------------------------------------------------------------

    @abstractmethod
    def draw_polygon(
        self,
        points: list[tuple[float, float]],
        fill: str,
        stroke: str,
        stroke_width: float = 1.0,
        opacity: float = 1.0,
        dash_array: str | None = None,
    ) -> None:
        """Fill and stroke a closed polygon.

        Args:
            points: Screen (u, v) coordinates of the polygon vertices.
            fill: CSS color string for the fill, or ``"none"`` for no fill.
            stroke: CSS color string for the outline.
            stroke_width: Stroke width in screen pixels.
            opacity: Overall opacity (0.0–1.0).
            dash_array: SVG-style dash pattern (e.g. ``"4 2"``). ``None`` = solid.
        """

    @abstractmethod
    def draw_line(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
        stroke: str,
        stroke_width: float = 1.0,
        dash_array: str | None = None,
    ) -> None:
        """Draw a straight line segment from p1 to p2.

        Args:
            p1: Start point (u, v).
            p2: End point (u, v).
            stroke: CSS color string.
            stroke_width: Line width in screen pixels.
            dash_array: SVG-style dash pattern or ``None``.
        """

    @abstractmethod
    def draw_text(
        self,
        text: str,
        u: float,
        v: float,
        font_size: float = 11.0,
        color: str = "#1a1a2e",
        anchor: str = "middle",
    ) -> None:
        """Render a text label at (u, v).

        Args:
            text: The string to render.
            u: Horizontal screen coordinate.
            v: Vertical screen coordinate.
            font_size: Font size in points/pixels.
            color: CSS text color.
            anchor: Text alignment — ``"start"``, ``"middle"``, or ``"end"``.
        """
    @abstractmethod
    def draw_circle(
        self,
        cx: float,
        cy: float,
        r: float,
        fill: str = "#ffffff",
        stroke: str = "#2c3e50",
        stroke_width: float = 1.5,
    ) -> None:
        """Draw a filled circle centred at (cx, cy) with radius r.

        Used to render billboarded :class:`~neuraldraft.core.primitives.OperatorNode`
        junctions.  Coordinates and radius are in screen pixels.

        Args:
            cx: Horizontal screen coordinate of the centre.
            cy: Vertical screen coordinate of the centre.
            r: Radius in screen pixels.
            fill: CSS fill color.
            stroke: CSS outline color.
            stroke_width: Stroke width in pixels.
        """
    @abstractmethod
    def save(self, path: str) -> None:
        """Write the complete drawing to a file at *path*.

        The file format is determined by the path extension (e.g. ``.svg``,
        ``.pdf``, ``.png``).
        """

    def set_viewbox(self, min_u: float, min_v: float, width: float, height: float) -> None:
        """Adjust the canvas viewport to show the given region.

        Called by the auto-sizing pass after all primitives are rendered.
        Backends that don't support viewport changes may ignore this.
        """

    # ------------------------------------------------------------------
    # Optional helpers — subclasses may override for efficiency
    # ------------------------------------------------------------------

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
        """Render text lying flat on a projected 3D face.

        The text is rendered centered at screen position (cx, cy), with its
        x-axis mapped to the screen direction (mat_a, mat_b) and y-axis mapped
        to the screen direction (mat_c, mat_d).  This makes the text appear to
        lie painted onto the face's parallelogram surface.

        Equivalent to the SVG transform ``matrix(mat_a, mat_b, mat_c, mat_d, cx, cy)``
        applied to a text element anchored at the local origin.

        The default implementation falls back to :meth:`draw_text` at (cx, cy)
        without the projection transform.  Backends that support matrix
        transforms should override this method.

        Args:
            text: The string to render. Newlines will be collapsed to spaces.
            cx: Horizontal screen coordinate of the text centre.
            cy: Vertical screen coordinate of the text centre.
            mat_a: Column 1, row 1 of the 2×2 projection sub-matrix.
            mat_b: Column 1, row 2 of the 2×2 projection sub-matrix.
            mat_c: Column 2, row 1 of the 2×2 projection sub-matrix.
            mat_d: Column 2, row 2 of the 2×2 projection sub-matrix.
            font_size: Font size in screen pixels.
            color: CSS color string.  Default is medium gray.
            bold: Render text in bold weight if True.
        """
        self.draw_text(text.replace("\n", " "), cx, cy, font_size=font_size, color=color)

    def draw_operator_symbol(
        self,
        cx: float,
        cy: float,
        r: float,
        symbol: str,
        color: str = "#1a1a2e",
        stroke_width: float = 1.5,
        font_size: float = 11.0,
    ) -> None:
        """Render a mathematical operator symbol centred inside a circle at (cx, cy).

        Known symbols are drawn geometrically (lines only) so that PNG
        rasterizers with incomplete Unicode font coverage still produce
        correct output.  Unknown symbols fall back to :meth:`draw_text`.

        Currently handled geometrically:
            ``⊕`` (U+2295) — circled plus:  horizontal + vertical cross.
            ``⊗`` (U+2297) — circled times: diagonal cross (×).
            ``⊞`` (U+229E) — squared plus:  horizontal + vertical cross.

        Args:
            cx: Horizontal screen coordinate of the circle centre.
            cy: Vertical screen coordinate of the circle centre.
            r: Circle radius in screen pixels (controls cross arm length).
            symbol: The operator character to render.
            color: CSS color for the symbol strokes.
            stroke_width: Line width in pixels.
            font_size: Font size used only for the fallback text path.
        """
        arm = r * 0.58  # arm length = ~58 % of radius
        if symbol in ("\u2295", "\u229e"):  # ⊕ or ⊞ — straight cross
            self.draw_line((cx - arm, cy), (cx + arm, cy), stroke=color, stroke_width=stroke_width)
            self.draw_line((cx, cy - arm), (cx, cy + arm), stroke=color, stroke_width=stroke_width)
        elif symbol == "\u2297":  # ⊗ — diagonal cross
            d = arm * 0.707
            self.draw_line((cx - d, cy - d), (cx + d, cy + d), stroke=color, stroke_width=stroke_width)
            self.draw_line((cx + d, cy - d), (cx - d, cy + d), stroke=color, stroke_width=stroke_width)
        else:
            self.draw_text(symbol, cx, cy, font_size=font_size, color=color, anchor="middle")

    def draw_arrow(
        self,
        points: list[tuple[float, float]],
        stroke: str = "#e74c3c",
        stroke_width: float = 1.5,
        dash_array: str | None = None,
    ) -> None:
        """Draw a directed polyline arrow with an arrowhead at the last point.

        ``points`` is an ordered list of (u, v) waypoints; the minimum is two
        points (a single segment).  Backends should draw a filled arrowhead at
        ``points[-1]`` in the direction of the last segment.

        The default implementation draws the polyline as a sequence of
        ``draw_line`` calls without an arrowhead; backends can override with
        a proper arrowhead marker.
        """
        for i in range(len(points) - 1):
            self.draw_line(points[i], points[i + 1], stroke=stroke, stroke_width=stroke_width, dash_array=dash_array)

    def get_bounds(self) -> tuple[float, float, float, float]:
        """Return (min_u, min_v, max_u, max_v) of all drawn content.

        Used by the renderer to auto-size the canvas.  The default
        implementation returns a zero bounding box; backends that track
        drawing bounds should override this.
        """
        return (0.0, 0.0, 0.0, 0.0)
