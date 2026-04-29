"""Macro layout — end-to-end linear flow.

Assigns 3D positions to all nodes in a :class:`~neuraldraft.ingestors.graph.LogicalGraph`
and produces a :class:`~neuraldraft.core.primitives.Scene` with one Cuboid (or
Stack) per node, arranged left-to-right along the x-axis.
"""

from __future__ import annotations

import math

from neuraldraft.core.primitives import Cuboid, FlowArrow, GhostBlock, Scene, Stack, StyleSpec
from neuraldraft.ingestors.graph import LogicalGraph, NodeType
from neuraldraft.layout.folding import fold_graph
from neuraldraft.styles.base import StyleSheet


# Default block dimensions (in 3D world units)
_DEFAULT_W = 2.0
_DEFAULT_H = 1.2
_DEFAULT_D = 1.2
_X_SPACING = 0.8  # gap between blocks along x-axis

# Reference parameter count for visual normalization.
# ~BERT-base transformer block: 4×768² (attn) + 2×768×3072 (MLP) ≈ 7 M params.
_REF_PARAMS = 7_000_000


def _param_to_scale(param_count: int) -> float:
    """Map parameter count to a visual scale factor.

    Uses sqrt normalization so that block *area* (w × h) is proportional
    to ``param_count``.  Clamped to [0.3, 4.0] to keep diagrams readable.
    """
    if param_count <= 0:
        return 0.5
    return max(0.3, min(math.sqrt(param_count / _REF_PARAMS), 4.0))


def _node_type_color(node_type: NodeType, palette: list[str]) -> str:
    """Map a NodeType to a face color from the style palette."""
    mapping = {
        NodeType.EMBEDDING: palette[0] if len(palette) > 0 else "#a8c8e8",
        NodeType.ATTENTION: palette[1] if len(palette) > 1 else "#f4a261",
        NodeType.LINEAR: palette[2] if len(palette) > 2 else "#a2d2a4",
        NodeType.NORM: palette[3] if len(palette) > 3 else "#d4a5d4",
        NodeType.ACTIVATION: palette[4] if len(palette) > 4 else "#f6c9a0",
        NodeType.CONV: palette[5] if len(palette) > 5 else "#b5cfe8",
        NodeType.OUTPUT_HEAD: palette[0] if len(palette) > 0 else "#e8c4a8",
    }
    return mapping.get(node_type, palette[2] if len(palette) > 2 else "#c0c0c0")


def _node_height(node, base_h: float) -> float:
    """Scale block height to represent learnable parameter count.

    Uses ``node.meta["param_count"]`` when available; falls back to
    ``hidden_size``-based scaling for manually constructed graphs.
    """
    param_count = node.meta.get("param_count", 0)
    if param_count > 0:
        return base_h * _param_to_scale(param_count)
    # Fallback: hidden_size proxy for backward compatibility
    hidden = node.meta.get("hidden_size", 768)
    scale = min(hidden / 768, 3.0)
    return base_h * max(0.5, scale)


class MacroLayout:
    """Produces a :class:`~neuraldraft.core.primitives.Scene` for a macro end-to-end view.

    Nodes are laid out left-to-right along the x-axis.  Nodes annotated with
    ``meta["repeat"] = N`` are rendered as :class:`~neuraldraft.core.primitives.Stack` primitives.

    Args:
        style: A :class:`~neuraldraft.styles.base.StyleSheet` controlling colors and fonts.
        abbreviate_layers: If True (default), run :func:`~neuraldraft.layout.folding.fold_graph`
                           before layout to collapse repeated blocks.
    """

    def __init__(self, style: StyleSheet, abbreviate_layers: bool = True) -> None:
        self.style = style
        self.abbreviate_layers = abbreviate_layers

    def layout(self, graph: LogicalGraph) -> Scene:
        """Assign positions and build a Scene.

        Args:
            graph: The architecture graph to lay out.

        Returns:
            A :class:`~neuraldraft.core.primitives.Scene` ready for rendering.
        """
        if self.abbreviate_layers:
            graph = fold_graph(graph)

        try:
            ordered_nodes = graph.topological_order()
        except RuntimeError:
            ordered_nodes = graph.nodes

        scene = Scene()
        x_cursor = 0.0

        for node in ordered_nodes:
            h = _node_height(node, _DEFAULT_H)
            w = _DEFAULT_W
            d = _DEFAULT_D
            face_color = _node_type_color(node.type, self.style.face_palette)
            style_spec = StyleSpec(
                face_color=face_color,
                edge_color=self.style.edge_color,
                edge_width=self.style.line_width,
                label_font_size=self.style.font_size,
                label_color=self.style.text_color,
            )

            repeat = node.meta.get("repeat", 1)
            stack_label = node.meta.get("stack_label", "")

            if repeat > 1 and stack_label:
                base_cuboid = Cuboid(
                    label=node.label,
                    x=x_cursor,
                    y=0.0,
                    z=0.0,
                    w=w,
                    h=h,
                    d=d,
                    style=style_spec,
                    id=node.id,
                )
                stack = Stack(
                    block=base_cuboid,
                    repeat_n=repeat,
                    visible_copies=3,
                    label_format=stack_label,
                    id=node.id,
                )
                scene.add(stack)
            else:
                cuboid = Cuboid(
                    label=node.label,
                    x=x_cursor,
                    y=0.0,
                    z=0.0,
                    w=w,
                    h=h,
                    d=d,
                    style=style_spec,
                    id=node.id,
                )
                scene.add(cuboid)

            x_cursor += w + _X_SPACING

        # Add directional arrows between consecutive nodes
        for edge in graph.edges:
            if edge.is_skip:
                arrow_style = StyleSpec(edge_color="#e74c3c", edge_width=1.2, dash_array="4 2")
            else:
                arrow_style = StyleSpec(edge_color=self.style.edge_color, edge_width=1.2)
            scene.add(FlowArrow(
                src_id=edge.src,
                dst_id=edge.dst,
                routing="over",
                label=edge.label,
                is_skip=edge.is_skip,
                style=arrow_style,
            ))

        return scene
