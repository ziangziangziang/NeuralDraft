"""Visual primitives for NeuralDraft scenes.

All primitives use 3D coordinates (x, y, z) in right-handed space.
The Renderer is responsible for projecting them to 2D screen coordinates
via a :class:`~neuraldraft.core.projection.Projector`.

Coordinate convention:
    x — rightward (columns in a diagram)
    y — upward (height / depth in a diagram)
    z — toward the viewer (visual depth / 3D effect)

Primitive sizes (w, h, d) are:
    w — width along the x-axis
    h — height along the y-axis
    d — depth along the z-axis
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal


# ──────────────────────────────────────────────────────────────────────────────
# Shape ABC — the universal base for all 3D visual elements
# ──────────────────────────────────────────────────────────────────────────────

class Shape(ABC):
    """Abstract base for every renderable 3D element.

    Every Shape exposes a uniform interface for:

    * **Anchors** — named 3D mount points that arrows and labels bind to.
    * **Bounding box** — axis-aligned min/max corners in 3D.
    * **Centroid** — single 3D point for depth-sorting.
    """

    @abstractmethod
    def anchors(self) -> dict[str, tuple[float, float, float]]:
        """Return named 3D anchor points for arrow attachment."""

    @abstractmethod
    def bounding_box(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Return ``(min_corner, max_corner)`` in 3D world space."""

    @abstractmethod
    def centroid(self) -> tuple[float, float, float]:
        """Single 3D point for depth-sorting (painter's algorithm)."""


# ──────────────────────────────────────────────────────────────────────────────
# Helper — box geometry shared by Cuboid and GhostBlock
# ──────────────────────────────────────────────────────────────────────────────

def _box_anchors(x: float, y: float, z: float,
                 w: float, h: float, d: float) -> dict[str, tuple[float, float, float]]:
    """Standard named anchors for an axis-aligned box.

    In addition to the semantic face-centre anchors, all eight corners are
    exposed as ``corner_a`` … ``corner_h`` using the same index convention
    as :meth:`Cuboid.corners`:

    * a (0) — bottom-back-left
    * b (1) — bottom-back-right
    * c (2) — bottom-front-right
    * d (3) — bottom-front-left
    * e (4) — top-back-left
    * f (5) — top-back-right
    * g (6) — top-front-right
    * h (7) — top-front-left
    """
    hz = d / 2
    hy = h / 2
    return {
        # ── Semantic face-centre anchors ─────────────────────────────────
        "center":            (x + w / 2, y + hy,    z + hz),
        "in":                (x,         y + hy,    z + hz),
        "out":               (x + w,     y + hy,    z + hz),
        "top":               (x + w / 2, y + h,     z + hz),
        "bottom":            (x + w / 2, y,         z + hz),
        "left":              (x,         y + hy,    z + hz),
        "right":             (x + w,     y + hy,    z + hz),
        "top_face_center":   (x + w / 2, y + h,     z + hz),
        "front_face_center": (x + w / 2, y + hy,    z + d),
        # ── Corner anchors (a–h, matching Cuboid.corners() index order) ──
        "corner_a":          (x,         y,         z),         # 0 bottom-back-left
        "corner_b":          (x + w,     y,         z),         # 1 bottom-back-right
        "corner_c":          (x + w,     y,         z + d),     # 2 bottom-front-right
        "corner_d":          (x,         y,         z + d),     # 3 bottom-front-left
        "corner_e":          (x,         y + h,     z),         # 4 top-back-left
        "corner_f":          (x + w,     y + h,     z),         # 5 top-back-right
        "corner_g":          (x + w,     y + h,     z + d),     # 6 top-front-right
        "corner_h":          (x,         y + h,     z + d),     # 7 top-front-left
    }


@dataclass
class StyleSpec:
    """Visual style for a single primitive.

    All color values are CSS-compatible strings (hex, rgba, named colors).
    """

    face_color: str = "#a8c8e8"
    """Top/front face fill color."""
    side_color: str | None = None
    """Side/bottom face color. If None, derived by darkening face_color."""
    edge_color: str = "#2c3e50"
    """Outline/edge stroke color."""
    edge_width: float = 1.5
    """Stroke width in screen pixels."""
    opacity: float = 0.8
    """Overall opacity (0.0–1.0). Values < 1 produce semi-transparent blocks
    that reveal interior (back) faces through the front faces.  Default 0.8
    gives a glass-like 3D appearance showing all 6 faces."""
    label_font_size: float = 13.0
    """Font size for the primitive's label in screen pixels."""
    label_color: str = "#1a1a2e"
    """Text color for labels."""
    dash_array: str | None = None
    """SVG dash array string (e.g. '4 2') for dashed edges. None = solid."""


@dataclass
class Cuboid(Shape):
    """A rectangular 3D block — the primary building block of architecture diagrams.

    Args:
        label: Human-readable label rendered on the front face.
        x: Left edge position along the x-axis.
        y: Bottom edge position along the y-axis.
        z: Back edge position along the z-axis.
        w: Width along x.
        h: Height along y.
        d: Depth along z.
        style: Visual style spec.
        id: Optional unique identifier for referencing in arrows.
    """

    label: str
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    w: float = 2.0
    h: float = 1.0
    d: float = 1.0
    style: StyleSpec = field(default_factory=StyleSpec)
    id: str | None = None
    xlabel: str = ""
    """Label for the width (x) edge, rendered below the bottom-front edge."""
    ylabel: str = ""
    """Label for the height (y) edge, rendered beside the front-left vertical edge."""
    zlabel: str = ""
    """Label for the depth (z) edge, rendered along the top-depth edge."""

    def corners(self) -> list[tuple[float, float, float]]:
        """Return the 8 corners of the cuboid in 3D space.

        Order: bottom-back-left, bottom-back-right, bottom-front-right,
               bottom-front-left, top-back-left, top-back-right,
               top-front-right, top-front-left.
        """
        x, y, z, w, h, d = self.x, self.y, self.z, self.w, self.h, self.d
        return [
            (x,     y,     z    ),  # 0 bottom-back-left
            (x + w, y,     z    ),  # 1 bottom-back-right
            (x + w, y,     z + d),  # 2 bottom-front-right
            (x,     y,     z + d),  # 3 bottom-front-left
            (x,     y + h, z    ),  # 4 top-back-left
            (x + w, y + h, z    ),  # 5 top-back-right
            (x + w, y + h, z + d),  # 6 top-front-right
            (x,     y + h, z + d),  # 7 top-front-left
        ]

    def centroid(self) -> tuple[float, float, float]:
        """3D centroid of the cuboid, used for depth sorting."""
        return (self.x + self.w / 2, self.y + self.h / 2, self.z + self.d / 2)

    def anchors(self) -> dict[str, tuple[float, float, float]]:
        return _box_anchors(self.x, self.y, self.z, self.w, self.h, self.d)

    def bounding_box(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return ((self.x, self.y, self.z), (self.x + self.w, self.y + self.h, self.z + self.d))


# ──────────────────────────────────────────────────────────────────────────────
# Trapezoid
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Trapezoid(Shape):
    """A tapered 3D block with different heights on the left and right faces.

    Represents dimensionality-changing layers (e.g. linear projections,
    pooling, upsampling).  When ``h_in > h_out`` the block visually
    narrows left-to-right (compression); ``h_in < h_out`` expands.

    The bottom face is always flat at ``y``.  The top face slopes linearly
    from ``y + h_in`` on the left to ``y + h_out`` on the right.

    Corner ordering matches :class:`Cuboid` (same 8-index face topology),
    so the renderer can draw it with the same face-polygon logic.
    """

    label: str
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    w: float = 2.0
    h_in: float = 1.5
    h_out: float = 0.8
    d: float = 1.0
    style: StyleSpec = field(default_factory=StyleSpec)
    id: str | None = None
    xlabel: str = ""
    """Label for the width (x) edge, rendered below the bottom-front edge."""
    ylabel: str = ""
    """Label for the height (y) edge, rendered beside the front-left vertical edge."""
    zlabel: str = ""
    """Label for the depth (z) edge, rendered along the top-depth edge."""

    def corners(self) -> list[tuple[float, float, float]]:
        """Return the 8 corners of the trapezoid in 3D space.

        Same index convention as :meth:`Cuboid.corners`.
        """
        x, y, z = self.x, self.y, self.z
        w, d = self.w, self.d
        h_in, h_out = self.h_in, self.h_out
        return [
            (x,     y,          z    ),  # 0 bottom-back-left
            (x + w, y,          z    ),  # 1 bottom-back-right
            (x + w, y,          z + d),  # 2 bottom-front-right
            (x,     y,          z + d),  # 3 bottom-front-left
            (x,     y + h_in,   z    ),  # 4 top-back-left
            (x + w, y + h_out,  z    ),  # 5 top-back-right
            (x + w, y + h_out,  z + d),  # 6 top-front-right
            (x,     y + h_in,   z + d),  # 7 top-front-left
        ]

    def centroid(self) -> tuple[float, float, float]:
        avg_h = (self.h_in + self.h_out) / 2
        return (self.x + self.w / 2, self.y + avg_h / 2, self.z + self.d / 2)

    def anchors(self) -> dict[str, tuple[float, float, float]]:
        hz = self.d / 2
        h_in_mid = self.y + self.h_in / 2
        h_out_mid = self.y + self.h_out / 2
        max_h = max(self.h_in, self.h_out)
        return {
            "center":            (self.x + self.w / 2, self.y + max_h / 2, self.z + hz),
            "in":                (self.x,              h_in_mid,            self.z + hz),
            "out":               (self.x + self.w,     h_out_mid,           self.z + hz),
            "top":               (self.x + self.w / 2, self.y + max_h,     self.z + hz),
            "bottom":            (self.x + self.w / 2, self.y,              self.z + hz),
            "left":              (self.x,              h_in_mid,            self.z + hz),
            "right":             (self.x + self.w,     h_out_mid,           self.z + hz),
            "top_face_center":   (self.x + self.w / 2, self.y + max_h,     self.z + hz),
            "front_face_center": (self.x + self.w / 2, self.y + max_h / 2, self.z + self.d),
        }

    def bounding_box(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        max_h = max(self.h_in, self.h_out)
        return ((self.x, self.y, self.z), (self.x + self.w, self.y + max_h, self.z + self.d))


@dataclass
class GhostBlock(Shape):
    """A wireframe or semi-transparent block representing a skipped/repeating unit.

    Used to show the 'cut' in an abbreviated stack or a skip-connection target.
    """

    label: str
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    w: float = 2.0
    h: float = 1.0
    d: float = 1.0
    ghost_style: Literal["wireframe", "translucent"] = "wireframe"
    style: StyleSpec = field(default_factory=lambda: StyleSpec(opacity=0.35, dash_array="4 2"))
    id: str | None = None

    def corners(self) -> list[tuple[float, float, float]]:
        """Return the 8 corners of the ghost block in 3D space (same layout as Cuboid)."""
        x, y, z, w, h, d = self.x, self.y, self.z, self.w, self.h, self.d
        return [
            (x,     y,     z    ),
            (x + w, y,     z    ),
            (x + w, y,     z + d),
            (x,     y,     z + d),
            (x,     y + h, z    ),
            (x + w, y + h, z    ),
            (x + w, y + h, z + d),
            (x,     y + h, z + d),
        ]

    def centroid(self) -> tuple[float, float, float]:
        return (self.x + self.w / 2, self.y + self.h / 2, self.z + self.d / 2)

    def anchors(self) -> dict[str, tuple[float, float, float]]:
        return _box_anchors(self.x, self.y, self.z, self.w, self.h, self.d)

    def bounding_box(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return ((self.x, self.y, self.z), (self.x + self.w, self.y + self.h, self.z + self.d))


@dataclass
class Stack:
    """A visually abbreviated stack of repeated identical blocks.

    Renders as a layered deck of cuboids offset by (offset_x, offset_y, offset_z),
    with a label showing the repeat count (e.g. '× 32').

    Args:
        block: The template cuboid to repeat.
        repeat_n: Total number of repetitions represented.
        visible_copies: How many physical copies to draw (default 3).
        label_format: Python format string for the count label. ``{n}`` is replaced
                      with ``repeat_n``.
        offset_x / offset_y / offset_z: Per-copy offset applied cumulatively.
    """

    block: Cuboid
    repeat_n: int = 1
    visible_copies: int = 3
    label_format: str = "× {n}"
    offset_x: float = 0.07
    offset_y: float = 0.07
    offset_z: float = 0.0
    id: str | None = None

    @property
    def count_label(self) -> str:
        return self.label_format.format(n=self.repeat_n)

    def expanded_blocks(self) -> list[Cuboid | GhostBlock]:
        """Return the list of drawable primitives representing this stack.

        Produces `visible_copies - 1` ghost blocks (back) plus one solid cuboid
        at the front, followed by a ghost 'break indicator' block.
        """
        copies: list[Cuboid | GhostBlock] = []
        n_back = min(self.visible_copies - 1, self.repeat_n - 1)
        for i in range(n_back):
            # Back ghost copies, slightly offset
            factor = n_back - i
            ghost = GhostBlock(
                label="",
                x=self.block.x - factor * self.offset_x,
                y=self.block.y - factor * self.offset_y,
                z=self.block.z - factor * self.offset_z,
                w=self.block.w,
                h=self.block.h,
                d=self.block.d,
                ghost_style="wireframe",
            )
            copies.append(ghost)
        # Front solid block
        copies.append(self.block)
        return copies

    def bounding_box(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Bounding box enclosing all expanded copies."""
        blocks = self.expanded_blocks()
        all_bbs = [b.bounding_box() for b in blocks]
        mn = tuple(min(bb[0][i] for bb in all_bbs) for i in range(3))
        mx = tuple(max(bb[1][i] for bb in all_bbs) for i in range(3))
        return (mn, mx)  # type: ignore[return-value]


@dataclass
class OperatorNode(Shape):
    """A billboarded 2D junction operator — Sum ⊕, Multiply ⊗, Concat ∥, etc.

    Renders as a circle with a centered symbol in *screen* (2D) space.
    The position (x, y, z) determines where the circle is anchored in 3D
    (projected to 2D for placement and depth-sorting), but the radius is
    fixed in screen pixels so the symbol is never distorted by the
    isometric projection (billboarding).

    Args:
        symbol: Unicode operator glyph, e.g. ``"⊕"`` (U+2295), ``"⊗"``
                (U+2297), or ``"∥"`` (U+2225).
        x: 3D x position (left-edge of the circle anchor column).
        y: 3D y position (vertical center of the node).
        z: 3D z position (depth).
        radius: Circle radius in screen pixels (not 3D units).
        style: Visual style — ``face_color`` fills the circle,
               ``edge_color`` strokes it, ``label_font_size`` sizes
               the symbol glyph.
        id: Optional unique identifier for :class:`FlowArrow` references.
    """

    symbol: str
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    radius: float = 18.0
    style: StyleSpec = field(default_factory=lambda: StyleSpec(
        face_color="#ffffff",
        edge_color="#2c3e50",
        edge_width=1.5,
        label_font_size=14.0,
        label_color="#1a1a2e",
    ))
    id: str | None = None

    def centroid(self) -> tuple[float, float, float]:
        """3D centroid of the node, used for depth sorting."""
        return (self.x, self.y, self.z)

    def anchors(self) -> dict[str, tuple[float, float, float]]:
        pt = (self.x, self.y, self.z)
        return {
            "center": pt, "in": pt, "out": pt,
            "top": pt, "bottom": pt, "left": pt, "right": pt,
        }

    def bounding_box(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        m = 0.5
        return (
            (self.x - m, self.y - m, self.z - m),
            (self.x + m, self.y + m, self.z + m),
        )


# ──────────────────────────────────────────────────────────────────────────────
# Cylinder
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Cylinder(Shape):
    """An isometric 3D cylinder — represents data stores, embedding tables,
    KV caches, memory buffers, or any storage-like module.

    The cylinder's axis runs along the y-axis (vertical).
    ``(x, y, z)`` is the centre of the bottom circle.

    Args:
        label: Human-readable label rendered on the top face.
        x: Centre-x of the bottom circle.
        y: Bottom of the cylinder (y-axis).
        z: Centre-z of the bottom circle.
        r: Radius in 3D world units.
        h: Height along y.
        style: Visual style spec.
        id: Optional unique identifier.
    """

    label: str
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    r: float = 0.8
    h: float = 1.0
    style: StyleSpec = field(default_factory=StyleSpec)
    id: str | None = None

    def centroid(self) -> tuple[float, float, float]:
        return (self.x, self.y + self.h / 2, self.z)

    def anchors(self) -> dict[str, tuple[float, float, float]]:
        hy = self.y + self.h / 2
        return {
            "center": (self.x,          hy,             self.z),
            "in":     (self.x - self.r,  hy,             self.z),
            "out":    (self.x + self.r,  hy,             self.z),
            "top":    (self.x,          self.y + self.h, self.z),
            "bottom": (self.x,          self.y,          self.z),
            "left":   (self.x - self.r,  hy,             self.z),
            "right":  (self.x + self.r,  hy,             self.z),
        }

    def bounding_box(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return (
            (self.x - self.r, self.y,          self.z - self.r),
            (self.x + self.r, self.y + self.h, self.z + self.r),
        )


@dataclass
class TextAnnotation:
    """A flat screen-space text note anchored at a 3D position.

    Rendered as a plain upright label (no isometric skew).  Use this for
    callout notes, count annotations, and captions that should remain
    readable regardless of view angle.

    Args:
        text: The annotation string.  ``\\n`` splits into multiple lines.
        x / y / z: 3D anchor position (projected to screen for placement).
        font_size: Font size in screen pixels.
        color: CSS color string.
        anchor: Horizontal alignment — ``"start"``, ``"middle"``, or ``"end"``.
        id: Optional unique identifier.
    """

    text: str
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    font_size: float = 10.0
    color: str = "#555555"
    anchor: str = "start"
    id: str | None = None

    def centroid(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def bounding_box(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        m = 0.3
        return (
            (self.x - m, self.y - m, self.z - m),
            (self.x + m, self.y + m, self.z + m),
        )


# ──────────────────────────────────────────────────────────────────────────────
# Bracket
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Bracket:
    """A screen-space grouping bracket that labels a span of blocks.

    Draws a square bracket (with top/bottom ticks and a vertical bar)
    between two projected 3D points, with a text label at the midpoint.
    Used to annotate sections like "Encoder × 32" or "Expert Pool".

    ``offset`` is the bracket arm length in screen pixels from the
    projected start/end line.

    Args:
        label: Text shown beside the bracket.
        x1 / y1 / z1: 3D position of the bracket start.
        x2 / y2 / z2: 3D position of the bracket end.
        offset: Screen-pixel distance of the bracket arm from the line.
        side: ``"right"`` or ``"left"`` relative to the start→end direction.
        tick: Screen-pixel length of the top/bottom tick marks.
        font_size: Font size for the label.
        color: CSS color string.
        id: Optional unique identifier.
    """

    label: str
    x1: float = 0.0
    y1: float = 0.0
    z1: float = 0.0
    x2: float = 0.0
    y2: float = 1.0
    z2: float = 0.0
    offset: float = 20.0
    side: Literal["left", "right"] = "right"
    tick: float = 8.0
    font_size: float = 10.0
    color: str = "#555555"
    id: str | None = None

    def centroid(self) -> tuple[float, float, float]:
        return (
            (self.x1 + self.x2) / 2,
            (self.y1 + self.y2) / 2,
            (self.z1 + self.z2) / 2,
        )

    def bounding_box(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        m = 0.5
        mn = (min(self.x1, self.x2) - m, min(self.y1, self.y2) - m, min(self.z1, self.z2) - m)
        mx = (max(self.x1, self.x2) + m, max(self.y1, self.y2) + m, max(self.z1, self.z2) + m)
        return (mn, mx)


# ──────────────────────────────────────────────────────────────────────────────
# CompoundBlock — container grouping multiple child primitives
# ──────────────────────────────────────────────────────────────────────────────

# Child primitive types that can live inside a CompoundBlock.
# FlowArrow is included so internal wiring is kept together.
_ChildPrimitive = (
    "Cuboid | Trapezoid | GhostBlock | Cylinder | OperatorNode"
    " | TextAnnotation | Bracket | FlowArrow"
)


@dataclass
class CompoundBlock(Shape):
    """A container grouping child primitives into a single logical unit.

    Represents multi-part modules such as a Transformer block (LayerNorm +
    Attention + MLP), where each sub-module is a separate primitive but the
    whole thing behaves as one block for arrow routing, stacking, and layout.

    Children are stored with **absolute** 3D positions.  The compound block
    computes its bounding box and anchors from its children automatically.

    The renderer flattens children into the scene draw list (similar to
    :class:`Stack`), optionally drawing a translucent background cuboid
    that wraps all children when ``show_outline`` is True.

    Args:
        label: Human-readable label for the entire compound block.
        children: Ordered list of child primitives.
        padding: Extra world-space padding around children for the outline.
        show_outline: If True, render a dashed translucent cuboid enclosing
                      all children.
        outline_style: Visual style for the outline cuboid.
        id: Optional unique identifier for external :class:`FlowArrow`
            connections.
    """

    label: str = ""
    children: list = field(default_factory=list)
    padding: float = 0.15
    show_outline: bool = True
    outline_style: StyleSpec = field(default_factory=lambda: StyleSpec(
        face_color="#e8e8e8",
        edge_color="#888888",
        edge_width=1.0,
        opacity=0.15,
        dash_array="6 3",
    ))
    id: str | None = None

    def _children_bbox(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Compute the axis-aligned bounding box enclosing all children."""
        mn = [float("inf")] * 3
        mx = [float("-inf")] * 3
        for child in self.children:
            if hasattr(child, "bounding_box"):
                c_mn, c_mx = child.bounding_box()
            elif isinstance(child, FlowArrow):
                continue  # arrows have no spatial extent
            else:
                continue
            for i in range(3):
                if c_mn[i] < mn[i]:
                    mn[i] = c_mn[i]
                if c_mx[i] > mx[i]:
                    mx[i] = c_mx[i]
        if mn[0] == float("inf"):
            return ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        return (tuple(mn), tuple(mx))  # type: ignore[return-value]

    def bounding_box(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        mn, mx = self._children_bbox()
        p = self.padding
        return (
            (mn[0] - p, mn[1] - p, mn[2] - p),
            (mx[0] + p, mx[1] + p, mx[2] + p),
        )

    def centroid(self) -> tuple[float, float, float]:
        mn, mx = self.bounding_box()
        return (
            (mn[0] + mx[0]) / 2,
            (mn[1] + mx[1]) / 2,
            (mn[2] + mx[2]) / 2,
        )

    def anchors(self) -> dict[str, tuple[float, float, float]]:
        mn, mx = self.bounding_box()
        w = mx[0] - mn[0]
        h = mx[1] - mn[1]
        d = mx[2] - mn[2]
        return _box_anchors(mn[0], mn[1], mn[2], w, h, d)

    def outline_cuboid(self) -> GhostBlock:
        """Return a GhostBlock representing the outline wrapper."""
        mn, mx = self.bounding_box()
        return GhostBlock(
            label=self.label,
            x=mn[0], y=mn[1], z=mn[2],
            w=mx[0] - mn[0],
            h=mx[1] - mn[1],
            d=mx[2] - mn[2],
            ghost_style="translucent",
            style=self.outline_style,
        )

    def expanded_primitives(self) -> list:
        """Return the flattened list of renderable primitives.

        If ``show_outline`` is True, the outline GhostBlock is prepended
        (drawn first → behind children).
        """
        result: list = []
        if self.show_outline:
            result.append(self.outline_cuboid())
        result.extend(self.children)
        return result


@dataclass
class FlowArrow:
    """A directed arrow connecting two primitives in a scene.

    The arrow references primitives by their ``id`` field. The Renderer
    resolves positions after layout is complete.

    Args:
        src_id: ``id`` of the source primitive.
        dst_id: ``id`` of the destination primitive.
        routing: ``"over"`` routes the arrow above intervening blocks;
                 ``"under"`` routes it below/behind them.
        label: Optional text label placed at the arrow midpoint.
        is_skip: Whether this is a skip/residual connection (rendered dashed).
        style: Visual style (dash, color, width).
    """

    src_id: str
    dst_id: str
    src_anchor: str = "out"
    dst_anchor: str = "in"
    routing: Literal["over", "under"] = "over"
    label: str = ""
    label_placement: Literal["midpoint", "above", "below"] = "midpoint"
    """Vertical placement of the arrow label relative to the arrow midpoint.
    ``"above"`` shifts the label up (smaller v), ``"below"`` shifts it down."""
    is_skip: bool = False
    clamp_silhouette: bool = True
    """When True (default) arrow endpoints are nudged to the shape silhouette in
    screen space.  Set False for arrows between stacked same-axis blocks where
    the silhouette clamp forces start/end to the same screen pixel."""
    bypass_offset: float = 0.0
    """Extra 3D-unit offset added to the left bypass lane for ``routing='under'``
    arrows.  Use > 0 to stagger multiple parallel skip connections."""
    style: StyleSpec = field(default_factory=lambda: StyleSpec(edge_color="#e74c3c", edge_width=1.5))


# A scene is an ordered collection of primitives.
ScenePrimitive = (
    Cuboid | Trapezoid | GhostBlock | Stack | CompoundBlock | FlowArrow
    | OperatorNode | Cylinder | TextAnnotation | Bracket
)


@dataclass
class Scene:
    """An ordered collection of primitives ready to be rendered.

    Primitives are drawn in list order (after depth sorting for solid objects).
    """

    primitives: list[ScenePrimitive] = field(default_factory=list)
    width_hint: float | None = None
    """Suggested canvas width in 3D units. If None, auto-computed from bounds."""
    height_hint: float | None = None
    """Suggested canvas height in 3D units. If None, auto-computed from bounds."""

    def add(self, primitive: ScenePrimitive) -> "Scene":
        """Append a primitive and return self for chaining."""
        self.primitives.append(primitive)
        return self

    def cuboids(self) -> list[Cuboid]:
        """Return all Cuboid primitives (not GhostBlocks, Stacks, or OperatorNodes)."""
        return [p for p in self.primitives if isinstance(p, Cuboid)]

    def arrows(self) -> list[FlowArrow]:
        return [p for p in self.primitives if isinstance(p, FlowArrow)]

    def get_by_id(self, id: str) -> ScenePrimitive | None:
        for p in self.primitives:
            if hasattr(p, "id") and p.id == id:
                return p
            if isinstance(p, Stack) and p.block.id == id:
                return p.block
            if isinstance(p, CompoundBlock):
                for child in p.children:
                    if hasattr(child, "id") and child.id == id:
                        return child
        return None

    def annotations(self) -> list["TextAnnotation"]:
        """Return all TextAnnotation primitives in the scene."""
        return [p for p in self.primitives if isinstance(p, TextAnnotation)]
