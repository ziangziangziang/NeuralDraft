"""Scene renderer — projects 3D primitives to 2D and calls Canvas draw methods.

The Renderer is the bridge between the geometry layer (Cuboid, FlowArrow, etc.)
and the output layer (SvgCanvas, CairoCanvas). It:
  1. Expands Stacks into individual drawable copies.
  2. Depth-sorts solid primitives (painter's algorithm).
  3. Projects 3D corners to 2D (u, v) using a Projector.
  4. Calls the appropriate Canvas draw_* methods.
  5. Draws FlowArrows last (always on top) using Manhattan (axis-aligned)
     routing: horizontal → vertical → horizontal steps in 3D space,
     producing strokes that are either strictly horizontal or strictly
     vertical in screen space while maintaining the isometric illusion.
"""

from __future__ import annotations

import math
from typing import cast

from neuraldraft.core.canvas import Canvas
from neuraldraft.core.primitives import (
    Bracket,
    CompoundBlock,
    Cuboid,
    Cylinder,
    FlowArrow,
    GhostBlock,
    OperatorNode,
    Scene,
    ScenePrimitive,
    Shape,
    Stack,
    StyleSpec,
    TextAnnotation,
    Trapezoid,
)
from neuraldraft.core.projection import Projector, ProjectionConfig


def _darken(hex_color: str, factor: float = 0.65) -> str:
    """Return a darkened version of a hex color for side faces."""
    hex_color = hex_color.strip("#")
    if len(hex_color) == 3:
        hex_color = "".join(c * 2 for c in hex_color)
    r = int(int(hex_color[0:2], 16) * factor)
    g = int(int(hex_color[2:4], 16) * factor)
    b = int(int(hex_color[4:6], 16) * factor)
    return f"#{r:02x}{g:02x}{b:02x}"


# Opacity below this value triggers back-face rendering so interior faces
# are visible through the semi-transparent front faces.
_TRANSPARENCY_THRESHOLD = 0.99

# Minimum v-span (screen pixels) of the top face before the label is
# moved to the front face and rotated 90°.  The top face v-span in
# standard isometric equals  d × sin(30°) × scale = d × 0.5 × scale.
# With default d=1.2 and scale=60 that gives 36 px — well above this.
_LABEL_TOP_THRESHOLD = 18.0  # px


# Type alias for anything that can appear in the id_map (all are Shapes)
_Anchored = Cuboid | Trapezoid | GhostBlock | OperatorNode | Cylinder | CompoundBlock

# Number of polygon segments used to approximate cylinder ellipses.
_CYL_SEGMENTS = 48


class Renderer:
    """Draws a :class:`~neuraldraft.core.primitives.Scene` onto a :class:`~neuraldraft.core.canvas.Canvas`.

    Args:
        projector: A configured :class:`~neuraldraft.core.projection.Projector`.
                   Defaults to standard isometric.
        canvas: The drawing surface implementation to render into.
    """

    def __init__(self, canvas: Canvas, projector: Projector | None = None) -> None:
        self.canvas = canvas
        self.projector = projector or Projector()

    def render(self, scene: Scene) -> None:
        """Render all primitives in *scene* onto the canvas.

        Painter's algorithm with interleaved arrow/block ordering:

          For each block B (sorted farthest-first by depth):
            - draw any arrow whose DST is B
            - draw B  (covers the arrowhead)
            - SRC block of that arrow is drawn later, covering the tail

          This gives the correct layering:
            Layer N+1  SRC block  (drawn last → in front → tail covered)
            Layer N    arrow SRC→DST
            Layer N-1  DST block  (drawn after arrow → covers arrowhead)

          Arrows to/from OperatorNodes are drawn after ALL blocks.
          Text annotations are always topmost.
        """
        from collections import defaultdict

        solid: list[Cuboid | Trapezoid | GhostBlock | Cylinder] = []
        operators: list[OperatorNode] = []
        arrows_block: list[FlowArrow] = []   # block-to-block, interleaved with blocks
        arrows_op: list[FlowArrow] = []      # to/from OperatorNodes, drawn after blocks
        annotations: list[TextAnnotation] = []
        brackets: list[Bracket] = []
        id_map: dict[str, _Anchored] = {}

        def _collect(prim: ScenePrimitive) -> None:
            if isinstance(prim, Stack):
                for block in prim.expanded_blocks():
                    solid.append(block)
                    if hasattr(block, "id") and block.id:
                        id_map[block.id] = block
            elif isinstance(prim, CompoundBlock):
                if prim.id:
                    id_map[prim.id] = prim  # type: ignore[assignment]
                for child in prim.expanded_primitives():
                    _collect(child)
            elif isinstance(prim, FlowArrow):
                arrows_block.append(prim)
            elif isinstance(prim, OperatorNode):
                operators.append(prim)
                if prim.id:
                    id_map[prim.id] = prim
            elif isinstance(prim, TextAnnotation):
                annotations.append(prim)
            elif isinstance(prim, Bracket):
                brackets.append(prim)
            elif isinstance(prim, (Cuboid, Trapezoid, GhostBlock, Cylinder)):
                solid.append(prim)
                if prim.id:
                    id_map[prim.id] = prim

        for prim in scene.primitives:
            _collect(prim)

        # Move arrows that touch OperatorNodes to the post-block list.
        for arrow in list(arrows_block):
            if isinstance(id_map.get(arrow.src_id), OperatorNode) or \
               isinstance(id_map.get(arrow.dst_id), OperatorNode):
                arrows_op.append(arrow)
                arrows_block.remove(arrow)

        # Sort blocks farthest-first (painter's algorithm).
        solid.sort(key=lambda b: self.projector.depth_key(*b.centroid()), reverse=True)

        # Group block-to-block arrows by their destination id so we can emit
        # each arrow immediately after its destination block is drawn.
        # This gives: DST drawn → arrow on DST's face → SRC drawn on top of tail.
        dst_arrows: dict[str, list[FlowArrow]] = defaultdict(list)
        orphan_arrows: list[FlowArrow] = []
        for arrow in arrows_block:
            dst = id_map.get(arrow.dst_id)
            if dst is not None:
                dst_arrows[arrow.dst_id].append(arrow)
            else:
                orphan_arrows.append(arrow)

        # 1. Draw blocks interleaved with their incoming arrows.
        # Draw incoming arrows BEFORE the block so the block covers the arrowhead.
        for block in solid:
            # Emit every arrow whose destination is this block (arrowhead behind block).
            block_id = getattr(block, "id", None)
            if block_id and block_id in dst_arrows:
                for arrow in dst_arrows.pop(block_id):
                    self._draw_arrow(arrow, id_map)
            # Draw block on top of incoming arrowheads.
            if isinstance(block, GhostBlock):
                self._draw_ghost(block)
            elif isinstance(block, Cylinder):
                self._draw_cylinder(block)
            else:
                self._draw_cuboid(block)

        # 2. Any remaining block arrows whose DST wasn't found in solid.
        for arrow in orphan_arrows:
            self._draw_arrow(arrow, id_map)
        for arrows in dst_arrows.values():
            for arrow in arrows:
                self._draw_arrow(arrow, id_map)

        # 3. OperatorNode circles (billboarded — above block faces).
        for op in operators:
            self._draw_operator(op)

        # 4. Arrows to/from OperatorNodes (must be visible above blocks).
        for arrow in arrows_op:
            self._draw_arrow(arrow, id_map)

        # 5. Text annotations and brackets — always topmost.
        for ann in annotations:
            self._draw_annotation(ann)
        for br in brackets:
            self._draw_bracket(br)

    # ------------------------------------------------------------------
    # Private draw helpers
    # ------------------------------------------------------------------

    def _draw_cuboid(self, block: Cuboid | Trapezoid) -> None:
        c = block.corners()
        proj = self.projector.project_many(c)
        style = block.style
        face_color = style.face_color
        side_color = style.side_color or _darken(face_color, 0.72)
        front_color = style.side_color or _darken(face_color, 0.55)
        edge = style.edge_color
        ew = style.edge_width
        op = style.opacity
        dash = style.dash_array

        # ── Front (viewer-facing) faces ────────────────────────────────────
        # Visible faces depend on z_u_sign (derived from view-direction cross
        # product — see ProjectionConfig docstring):
        #
        #   z_u_sign = +1  (z→lower-right, viewer upper-LEFT):
        #              TOP [4,5,6,7]  +  LEFT [0,3,7,4]  +  FRONT [3,2,6,7]
        #
        #   z_u_sign = −1  (z→lower-left, viewer upper-RIGHT):
        #              TOP [4,5,6,7]  +  RIGHT [1,2,6,5]  +  FRONT [3,2,6,7]
        top   = [proj[4], proj[5], proj[6], proj[7]]
        front = [proj[3], proj[2], proj[6], proj[7]]
        if self.projector.config.z_u_sign < 0:
            vis_side  = [proj[1], proj[2], proj[6], proj[5]]  # visible:  RIGHT
            back_side = [proj[0], proj[3], proj[7], proj[4]]  # hidden:   LEFT
        else:
            vis_side  = [proj[0], proj[3], proj[7], proj[4]]  # visible:  LEFT
            back_side = [proj[1], proj[2], proj[6], proj[5]]  # hidden:   RIGHT

        # ── Back (viewer-hidden) faces — only drawn when partially transparent ──
        # When 0 < opacity < 1 the front faces let the interior through.
        # Draw order within the block (farthest → closest to viewer):
        #   BACK [0,1,5,4]   z = block.z     (deepest in z, draw first)
        #   BOTTOM [0,1,2,3] y = block.y     (floor)
        #   hidden side                       (closest hidden face to viewer)
        if op < _TRANSPARENCY_THRESHOLD:
            back_face_color  = _darken(face_color, 0.28)
            bottom_face_color = _darken(face_color, 0.38)
            back_side_color  = _darken(face_color, 0.48)
            back_poly   = [proj[0], proj[1], proj[5], proj[4]]
            bottom_poly = [proj[0], proj[1], proj[2], proj[3]]
            self.canvas.draw_polygon(back_poly,   fill=back_face_color,  stroke=edge, stroke_width=ew, opacity=op, dash_array=dash)
            self.canvas.draw_polygon(bottom_poly, fill=bottom_face_color, stroke=edge, stroke_width=ew, opacity=op, dash_array=dash)
            self.canvas.draw_polygon(back_side,   fill=back_side_color,  stroke=edge, stroke_width=ew, opacity=op, dash_array=dash)

        # ── Front faces (always drawn, on top of back faces) ──────────────
        self.canvas.draw_polygon(top,      fill=face_color,  stroke=edge, stroke_width=ew, opacity=op, dash_array=dash)
        self.canvas.draw_polygon(vis_side, fill=side_color,  stroke=edge, stroke_width=ew, opacity=op, dash_array=dash)
        self.canvas.draw_polygon(front,    fill=front_color, stroke=edge, stroke_width=ew, opacity=op, dash_array=dash)

        # ── Label: top face when there is room, front face (rotated 90°) when thin ──
        if block.label:
            p2, p3 = proj[2], proj[3]
            p4, p5, p6, p7 = proj[4], proj[5], proj[6], proj[7]

            # Measure how many screen pixels tall the top face appears
            top_v_span = max(p[1] for p in (p4, p5, p6, p7)) - min(p[1] for p in (p4, p5, p6, p7))

            if top_v_span >= _LABEL_TOP_THRESHOLD:
                # ── Top face: text lies flat on the parallelogram ──────────
                cx = (p4[0] + p5[0] + p6[0] + p7[0]) / 4
                cy = (p4[1] + p5[1] + p6[1] + p7[1]) / 4
                # Width-edge direction: p4 → p5 (along x, horizontal in isometric)
                ew_u = p5[0] - p4[0]
                ew_v = p5[1] - p4[1]
                ew_len = math.sqrt(ew_u * ew_u + ew_v * ew_v)
                if ew_len > 1e-9:
                    ew_u /= ew_len; ew_v /= ew_len
                else:
                    ew_u, ew_v = 1.0, 0.0
                # Depth-edge direction: p4 → p7 (along z, ±30° per z_u_sign)
                ed_u = p7[0] - p4[0]
                ed_v = p7[1] - p4[1]
                ed_len = math.sqrt(ed_u * ed_u + ed_v * ed_v)
                if ed_len > 1e-9:
                    ed_u /= ed_len; ed_v /= ed_len
                else:
                    ed_u, ed_v = 0.0, 1.0
                self.canvas.draw_text_projected(
                    block.label, cx, cy,
                    ew_u, ew_v,  # text x-axis → width direction
                    ed_u, ed_v,  # text y-axis → depth direction
                    font_size=style.label_font_size, color=style.label_color, bold=True,
                )
            else:
                # ── Front face: text rotated 90° CCW (reads bottom → top) ─
                # Front face corners: p3(BL), p2(BR), p6(TR), p7(TL)
                cx = (p3[0] + p2[0] + p6[0] + p7[0]) / 4
                cy = (p3[1] + p2[1] + p6[1] + p7[1]) / 4
                # Height direction: p3 → p7 (pointing upward in screen)
                fh_u = p7[0] - p3[0]
                fh_v = p7[1] - p3[1]
                fh_len = math.sqrt(fh_u * fh_u + fh_v * fh_v)
                if fh_len > 1e-9:
                    fh_u /= fh_len; fh_v /= fh_len
                else:
                    fh_u, fh_v = 0.0, -1.0
                # Width direction: p7 → p6 (pointing rightward in screen)
                fw_u = p6[0] - p7[0]
                fw_v = p6[1] - p7[1]
                fw_len = math.sqrt(fw_u * fw_u + fw_v * fw_v)
                if fw_len > 1e-9:
                    fw_u /= fw_len; fw_v /= fw_len
                else:
                    fw_u, fw_v = 1.0, 0.0
                # 90° CCW: text x-axis → height dir (chars advance upward),
                #          text y-axis → width dir  (baselines run rightward)
                self.canvas.draw_text_projected(
                    block.label, cx, cy,
                    fh_u, fh_v,  # text x-axis → face height (bottom→top)
                    fw_u, fw_v,  # text y-axis → face width
                    font_size=style.label_font_size, color=style.label_color, bold=True,
                )

        # ── Edge labels: xlabel (x-edge), ylabel (y-edge), zlabel (z-edge) ──
        edge_color = style.label_color if hasattr(style, "label_color") else "#555555"
        edge_font = max(8.0, style.label_font_size - 2.0)

        if getattr(block, "xlabel", ""):
            # Bottom-front edge: midpoint of proj[3] → proj[2]
            xu = (proj[3][0] + proj[2][0]) / 2
            xv = (proj[3][1] + proj[2][1]) / 2 + edge_font + 2
            self.canvas.draw_text(
                block.xlabel, xu, xv,
                font_size=edge_font, color=edge_color, anchor="middle",
            )

        if getattr(block, "ylabel", ""):
            # Front-left vertical edge: midpoint of proj[3] → proj[7]
            yu = (proj[3][0] + proj[7][0]) / 2 - 6
            yv = (proj[3][1] + proj[7][1]) / 2
            self.canvas.draw_text(
                block.ylabel, yu, yv,
                font_size=edge_font, color=edge_color, anchor="end",
            )

        if getattr(block, "zlabel", ""):
            # Top-depth edge: midpoint of proj[4] → proj[7] (left depth edge of top face)
            zu = (proj[4][0] + proj[7][0]) / 2
            zv = (proj[4][1] + proj[7][1]) / 2 - 6
            self.canvas.draw_text(
                block.zlabel, zu, zv,
                font_size=edge_font, color=edge_color, anchor="middle",
            )

    def _draw_ghost(self, block: GhostBlock) -> None:
        style = block.style
        c = block.corners()
        proj = self.projector.project_many(c)
        edge = style.edge_color
        ew = style.edge_width
        dash = style.dash_array or "4 2"
        fill = style.face_color if block.ghost_style == "translucent" else "none"
        op = style.opacity

        top = [proj[4], proj[5], proj[6], proj[7]]
        front = [proj[3], proj[2], proj[6], proj[7]]
        if self.projector.config.z_u_sign < 0:
            side = [proj[1], proj[2], proj[6], proj[5]]   # RIGHT face
        else:
            side = [proj[0], proj[3], proj[7], proj[4]]   # LEFT face

        for face in (top, side, front):
            self.canvas.draw_polygon(face, fill=fill, stroke=edge, stroke_width=ew, opacity=op, dash_array=dash)

    def _draw_operator(self, node: OperatorNode) -> None:
        """Draw a billboarded circular operator node at the node's projected 3D position."""
        uc, vc = self.projector.project(node.x, node.y, node.z)
        style = node.style
        self.canvas.draw_circle(
            uc, vc, node.radius,
            fill=style.face_color,
            stroke=style.edge_color,
            stroke_width=style.edge_width,
        )
        if node.symbol:
            self.canvas.draw_operator_symbol(
                uc, vc,
                node.radius,
                node.symbol,
                color=style.label_color,
                stroke_width=style.edge_width,
                font_size=style.label_font_size,
            )

    def _draw_annotation(self, ann: TextAnnotation) -> None:
        """Render a TextAnnotation at its projected 3D position."""
        u, v = self.projector.project(ann.x, ann.y, ann.z)
        line_h = ann.font_size * 1.4
        for i, line in enumerate(ann.text.split("\n")):
            self.canvas.draw_text(
                line, u, v + i * line_h,
                font_size=ann.font_size,
                color=ann.color,
                anchor=ann.anchor,
            )

    def _draw_cylinder(self, cyl: Cylinder) -> None:
        """Draw an isometric cylinder (elliptical top + side face + optional back)."""
        N = _CYL_SEGMENTS
        angles = [2 * math.pi * i / N for i in range(N)]

        bot_3d = [(cyl.x + cyl.r * math.cos(a), cyl.y, cyl.z + cyl.r * math.sin(a)) for a in angles]
        top_3d = [(cyl.x + cyl.r * math.cos(a), cyl.y + cyl.h, cyl.z + cyl.r * math.sin(a)) for a in angles]

        bot_2d = self.projector.project_many(bot_3d)
        top_2d = self.projector.project_many(top_3d)

        style = cyl.style
        face_color = style.face_color
        side_color = style.side_color or _darken(face_color, 0.72)
        edge = style.edge_color
        ew = style.edge_width
        op = style.opacity

        # Find left-most and right-most tangent indices in screen-u
        top_us = [p[0] for p in top_2d]
        idx_l = min(range(N), key=lambda i: top_us[i])
        idx_r = max(range(N), key=lambda i: top_us[i])

        # Split into two arcs (front and back)
        def _arc(start: int, end: int) -> list[int]:
            if start <= end:
                return list(range(start, end + 1))
            return list(range(start, N)) + list(range(0, end + 1))

        arc_a = _arc(idx_r, idx_l)
        arc_b = _arc(idx_l, idx_r)

        # Front arc = the one with larger average v (lower on screen = viewer-facing)
        avg_v_a = sum(bot_2d[i][1] for i in arc_a) / max(len(arc_a), 1)
        avg_v_b = sum(bot_2d[i][1] for i in arc_b) / max(len(arc_b), 1)
        if avg_v_a > avg_v_b:
            front, back = arc_a, arc_b
        else:
            front, back = arc_b, arc_a

        # Back faces (only if semi-transparent)
        if op < _TRANSPARENCY_THRESHOLD:
            back_fill = _darken(face_color, 0.38)
            bot_fill = _darken(face_color, 0.32)
            back_side = [bot_2d[i] for i in back] + [top_2d[i] for i in reversed(back)]
            self.canvas.draw_polygon(back_side, fill=back_fill, stroke=edge, stroke_width=ew, opacity=op)
            self.canvas.draw_polygon(list(bot_2d), fill=bot_fill, stroke=edge, stroke_width=ew, opacity=op)

        # Front side surface
        side_poly = [bot_2d[i] for i in front] + [top_2d[i] for i in reversed(front)]
        self.canvas.draw_polygon(side_poly, fill=side_color, stroke=edge, stroke_width=ew, opacity=op)

        # Top ellipse (always visible)
        self.canvas.draw_polygon(list(top_2d), fill=face_color, stroke=edge, stroke_width=ew, opacity=op)

        # Label centred on top ellipse
        if cyl.label:
            cx = sum(p[0] for p in top_2d) / N
            cy = sum(p[1] for p in top_2d) / N
            self.canvas.draw_text(
                cyl.label, cx, cy,
                font_size=style.label_font_size, color=style.label_color,
            )

    def _draw_bracket(self, br: Bracket) -> None:
        """Draw a screen-space grouping bracket between two projected 3D points."""
        u1, v1 = self.projector.project(br.x1, br.y1, br.z1)
        u2, v2 = self.projector.project(br.x2, br.y2, br.z2)

        du, dv = u2 - u1, v2 - v1
        length = math.sqrt(du * du + dv * dv)
        if length < 1e-9:
            return

        # Perpendicular direction (points outward from the span)
        if br.side == "right":
            nu, nv = dv / length, -du / length   # 90° clockwise
        else:
            nu, nv = -dv / length, du / length    # 90° counter-clockwise

        arm = br.offset
        tk = br.tick

        # Three lines: top tick, vertical bar, bottom tick
        t1_out = (u1 + nu * arm, v1 + nv * arm)
        t1_tick = (u1 + nu * (arm - tk), v1 + nv * (arm - tk))
        t2_out = (u2 + nu * arm, v2 + nv * arm)
        t2_tick = (u2 + nu * (arm - tk), v2 + nv * (arm - tk))

        self.canvas.draw_line(t1_tick, t1_out, stroke=br.color, stroke_width=1.0)
        self.canvas.draw_line(t1_out, t2_out, stroke=br.color, stroke_width=1.0)
        self.canvas.draw_line(t2_tick, t2_out, stroke=br.color, stroke_width=1.0)

        # Label at midpoint, offset slightly further out
        mid_u = (u1 + u2) / 2 + nu * (arm + 6)
        mid_v = (v1 + v2) / 2 + nv * (arm + 6)
        anchor = "start" if br.side == "right" else "end"
        self.canvas.draw_text(
            br.label, mid_u, mid_v,
            font_size=br.font_size, color=br.color, anchor=anchor,
        )

    # ------------------------------------------------------------------
    # Silhouette helpers
    # ------------------------------------------------------------------

    def _silhouette_proj(self, shape: _Anchored) -> list[tuple[float, float]]:
        """Return projected silhouette points for a shape (for arrow clamping)."""
        if isinstance(shape, (Cuboid, Trapezoid, GhostBlock)):
            return self.projector.project_many(shape.corners())
        if isinstance(shape, CompoundBlock):
            # Use outline cuboid corners for silhouette
            return self.projector.project_many(shape.outline_cuboid().corners())
        if isinstance(shape, Cylinder):
            N = 24
            angles = [2 * math.pi * i / N for i in range(N)]
            pts: list[tuple[float, float, float]] = []
            for a in angles:
                pts.append((shape.x + shape.r * math.cos(a), shape.y + shape.h, shape.z + shape.r * math.sin(a)))
                pts.append((shape.x + shape.r * math.cos(a), shape.y, shape.z + shape.r * math.sin(a)))
            return self.projector.project_many(pts)
        return []

    def _draw_arrow(
        self,
        arrow: FlowArrow,
        id_map: dict[str, _Anchored],
    ) -> None:
        """Draw a Manhattan-routed polyline arrow between two primitives.

        Uses Shape.anchors() to resolve named 3D mount points via
        ``arrow.src_anchor`` and ``arrow.dst_anchor``.
        """
        src = id_map.get(arrow.src_id)
        dst = id_map.get(arrow.dst_id)
        if src is None or dst is None:
            return

        # ------------------------------------------------------------------
        # 1. Resolve 3D anchor positions via Shape protocol
        # ------------------------------------------------------------------
        src_anchors = src.anchors()
        dst_anchors = dst.anchors()
        sx_3d, sy_3d, sz_3d = src_anchors.get(arrow.src_anchor, src_anchors["out"])
        dx_3d, dy_3d, dz_3d = dst_anchors.get(arrow.dst_anchor, dst_anchors["in"])

        # ------------------------------------------------------------------
        # 2. Build Manhattan waypoints in 3D
        # ------------------------------------------------------------------
        if arrow.routing == "under":
            # Route via a bypass lane to the LEFT of the block column so skip/
            # residual arrows are visually separated from the main data-flow.
            # bypass_offset staggers multiple parallel skip arrows.
            bypass_x = min(sx_3d, dx_3d) - 1.5 - arrow.bypass_offset
            bypass_z = (sz_3d + dz_3d) / 2.0
            waypoints_3d: list[tuple[float, float, float]] = [
                (sx_3d, sy_3d, sz_3d),
                (bypass_x, sy_3d, bypass_z),
                (bypass_x, dy_3d, bypass_z),
                (dx_3d, dy_3d, dz_3d),
            ]
        else:
            mid_x = (sx_3d + dx_3d) / 2.0
            mid_z = (sz_3d + dz_3d) / 2.0
            waypoints_3d = [
                (sx_3d, sy_3d, sz_3d),
                (mid_x, sy_3d, mid_z),
                (mid_x, dy_3d, mid_z),
                (dx_3d, dy_3d, dz_3d),
            ]

        # De-duplicate consecutive identical waypoints
        deduped: list[tuple[float, float, float]] = [waypoints_3d[0]]
        for wp in waypoints_3d[1:]:
            prev = deduped[-1]
            if abs(wp[0] - prev[0]) > 1e-9 or abs(wp[1] - prev[1]) > 1e-9 or abs(wp[2] - prev[2]) > 1e-9:
                deduped.append(wp)

        # ------------------------------------------------------------------
        # 3. Project to 2D screen space
        # ------------------------------------------------------------------
        pts_2d = [self.projector.project(*wp) for wp in deduped]

        # ------------------------------------------------------------------
        # 3b. Silhouette clamping for volumetric shapes
        # ------------------------------------------------------------------
        if arrow.clamp_silhouette and not isinstance(src, OperatorNode) and len(pts_2d) >= 2:
            sp = self._silhouette_proj(src)
            if sp:
                pts_2d[0] = (max(p[0] for p in sp), pts_2d[0][1])

        if arrow.clamp_silhouette and not isinstance(dst, OperatorNode) and len(pts_2d) >= 2:
            dp = self._silhouette_proj(dst)
            if dp:
                pts_2d[-1] = (min(p[0] for p in dp), pts_2d[-1][1])

        # ------------------------------------------------------------------
        # 4. For OperatorNode endpoints, nudge to circle edge
        # ------------------------------------------------------------------
        if isinstance(src, OperatorNode) and len(pts_2d) >= 2:
            uc, vc = pts_2d[0]
            un, vn = pts_2d[1]
            dx2 = un - uc
            dy2 = vn - vc
            dist = math.sqrt(dx2 * dx2 + dy2 * dy2)
            if dist > src.radius:
                pts_2d[0] = (uc + dx2 / dist * src.radius, vc + dy2 / dist * src.radius)

        if isinstance(dst, OperatorNode) and len(pts_2d) >= 2:
            uc, vc = pts_2d[-1]
            up, vp = pts_2d[-2]
            dx2 = uc - up
            dy2 = vc - vp
            dist = math.sqrt(dx2 * dx2 + dy2 * dy2)
            if dist > dst.radius:
                frac = (dist - dst.radius) / dist
                pts_2d[-1] = (up + dx2 * frac, vp + dy2 * frac)

        # ------------------------------------------------------------------
        # 5. Draw
        # ------------------------------------------------------------------
        style = arrow.style
        dash = "4 3" if arrow.is_skip else style.dash_array
        self.canvas.draw_arrow(
            pts_2d,
            stroke=style.edge_color,
            stroke_width=style.edge_width,
            dash_array=dash,
        )

        if arrow.label:
            mid_u = (pts_2d[0][0] + pts_2d[-1][0]) / 2
            mid_v = (pts_2d[0][1] + pts_2d[-1][1]) / 2
            placement = getattr(arrow, "label_placement", "midpoint")
            if placement == "above":
                mid_v -= 12
            elif placement == "below":
                mid_v += 4
            else:  # "midpoint" — original behaviour with a slight upward nudge
                mid_v -= 8
            self.canvas.draw_text(arrow.label, mid_u, mid_v, font_size=9.0, color="#555")

    # ------------------------------------------------------------------
    # Auto-sizing helpers
    # ------------------------------------------------------------------

    def compute_scene_bounds(self, scene: Scene, padding: float = 40.0) -> tuple[float, float, float, float]:
        """Project all primitives and return ``(min_u, min_v, max_u, max_v)`` + padding.

        This two-pass approach: first compute 2D extent of all shapes, then
        return bounds suitable for ``set_viewbox()``.
        """
        min_u = float("inf")
        min_v = float("inf")
        max_u = float("-inf")
        max_v = float("-inf")

        def _expand(pu: float, pv: float) -> None:
            nonlocal min_u, min_v, max_u, max_v
            if pu < min_u: min_u = pu
            if pv < min_v: min_v = pv
            if pu > max_u: max_u = pu
            if pv > max_v: max_v = pv

        for prim in scene.primitives:
            if isinstance(prim, Stack):
                for block in prim.expanded_blocks():
                    for pt in self.projector.project_many(block.corners()):
                        _expand(*pt)
            elif isinstance(prim, CompoundBlock):
                outline = prim.outline_cuboid()
                for pt in self.projector.project_many(outline.corners()):
                    _expand(*pt)
            elif isinstance(prim, (Cuboid, Trapezoid, GhostBlock)):
                for pt in self.projector.project_many(prim.corners()):
                    _expand(*pt)
            elif isinstance(prim, Cylinder):
                N = 24
                angles = [2 * math.pi * i / N for i in range(N)]
                pts_3d = [(prim.x + prim.r * math.cos(a), prim.y + prim.h, prim.z + prim.r * math.sin(a)) for a in angles]
                pts_3d += [(prim.x + prim.r * math.cos(a), prim.y, prim.z + prim.r * math.sin(a)) for a in angles]
                for pt in self.projector.project_many(pts_3d):
                    _expand(*pt)
            elif isinstance(prim, OperatorNode):
                uc, vc = self.projector.project(prim.x, prim.y, prim.z)
                _expand(uc - prim.radius, vc - prim.radius)
                _expand(uc + prim.radius, vc + prim.radius)
            elif isinstance(prim, TextAnnotation):
                u, v = self.projector.project(prim.x, prim.y, prim.z)
                est_w = prim.font_size * len(prim.text) * 0.35
                _expand(u - est_w, v - prim.font_size)
                _expand(u + est_w, v + prim.font_size * 1.4 * prim.text.count("\n"))
            elif isinstance(prim, Bracket):
                for px, py, pz in [(prim.x1, prim.y1, prim.z1), (prim.x2, prim.y2, prim.z2)]:
                    u, v = self.projector.project(px, py, pz)
                    _expand(u - prim.offset - 30, v - prim.font_size)
                    _expand(u + prim.offset + 30, v + prim.font_size)

        if min_u == float("inf"):
            return (0.0, 0.0, 400.0, 300.0)

        return (min_u - padding, min_v - padding, max_u + padding, max_v + padding)
