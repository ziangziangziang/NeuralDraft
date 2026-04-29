"""Transformer architecture template.

Renders a stacked "sandwich" Transformer diagram:
Embedding → [× N Transformer Blocks] → LM Head

Each block is labeled with the repeat count via a Stack primitive.
Residual arrows bypass the stack with routing="over".
"""

from __future__ import annotations

import math

from neuraldraft.core.primitives import (
    Bracket,
    Cuboid,
    FlowArrow,
    Scene,
    Stack,
    StyleSpec,
    TextAnnotation,
)
from neuraldraft.ingestors.graph import LogicalGraph, NodeType
from neuraldraft.styles.base import StyleSheet

# Reference param count for height normalization (same as macro.py).
_REF_PARAMS = 7_000_000


_W = 2.0
_H = 1.2
_D = 1.2
_Y_STEP = 1.8   # vertical spacing between blocks
_BASE_X = 0.0


def _fmt_params(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.1f}B params"
    if n >= 1_000_000:
        return f"{n / 1e6:.0f}M params"
    if n >= 1_000:
        return f"{n / 1e3:.0f}K params"
    return f"{n} params"


def build(graph: LogicalGraph, style: StyleSheet) -> Scene:
    """Build a macro-level Transformer architecture scene.

    Stacks are arranged vertically (y-axis).  Residual connections are drawn
    as ``FlowArrow(routing="over")`` bypassing each block.

    Args:
        graph: A :class:`~neuraldraft.ingestors.graph.LogicalGraph` where the
               representative transformer block node has ``meta["repeat"] = N``.
        style: Visual style.

    Returns:
        A :class:`~neuraldraft.core.primitives.Scene`.
    """
    palette = style.face_palette
    scene = Scene()
    y = 0.0

    try:
        ordered = graph.topological_order()
    except RuntimeError:
        ordered = graph.nodes

    prev_id: str | None = None
    all_nodes = list(ordered)
    total_params = sum(n.meta.get("param_count", 0) for n in all_nodes)

    for i, node in enumerate(all_nodes):
        repeat = node.meta.get("repeat", 1)
        param_count = node.meta.get("param_count", 0)
        hidden = node.meta.get("hidden_size", 0)
        num_heads = node.meta.get("num_heads", 0)
        num_kv_heads = node.meta.get("num_kv_heads", num_heads)
        intermediate_size = node.meta.get("intermediate_size", 0)

        if param_count > 0:
            h_scale = max(0.3, min(math.sqrt(param_count / _REF_PARAMS), 4.0))
        else:
            ref_h = hidden if hidden else 768
            h_scale = max(0.6, min(ref_h / 768, 2.5))
        h = _H * h_scale

        color_map = {
            NodeType.EMBEDDING: palette[0] if palette else "#a8c8e8",
            NodeType.ATTENTION: palette[1] if len(palette) > 1 else "#f4a261",
            NodeType.OUTPUT_HEAD: palette[6] if len(palette) > 6 else "#e8c4a8",
        }
        face_color = color_map.get(node.type, palette[2] if len(palette) > 2 else "#a2d2a4")

        spec = StyleSpec(
            face_color=face_color,
            edge_color=style.edge_color,
            edge_width=style.line_width,
            label_font_size=style.font_size,
            label_color=style.text_color,
        )

        if repeat > 1:
            base = Cuboid(
                label="", x=_BASE_X, y=y, z=0.0,
                w=_W, h=h, d=_D, style=spec, id=node.id,
            )
            prim = Stack(
                block=base,
                repeat_n=repeat,
                visible_copies=2,       # 1 ghost + 1 solid — clear "this repeats" cue
                label_format=f"× {repeat}",
                id=node.id,
            )
        else:
            prim = Cuboid(
                label="", x=_BASE_X, y=y, z=0.0,
                w=_W, h=h, d=_D, style=spec, id=node.id,
            )

        scene.add(prim)

        # ── Block name label: flat text just left of front-left edge ──────
        # z=0.0 keeps the label at the front (leftmost screen u for this face).
        # anchor="end" → text grows further left, never overlapping geometry.
        scene.add(TextAnnotation(
            text=node.label,
            x=_BASE_X - 0.3, y=y + h / 2, z=0.0,
            font_size=style.font_size + 1.0,
            color=style.text_color,
            anchor="end",
        ))

        # ── External dimension annotation to the RIGHT of the block ──────
        # Placed in 3D at x = block_right + gap, vertically centred on block.
        # Uses anchor="start" so text grows rightward, never clipped.
        if node.type == NodeType.EMBEDDING and hidden:
            dim_text = f"d = {hidden}  ·  vocab = {node.meta.get('vocab_size', '?')}"
        elif node.type == NodeType.ATTENTION and hidden:
            gqa = num_kv_heads and num_kv_heads < num_heads
            attn = f"{num_heads}Q / {num_kv_heads}KV  (GQA)" if gqa else f"{num_heads} heads"
            ffn = f"  ·  FFN = {intermediate_size}" if intermediate_size else ""
            rpt = f"  ·  × {repeat} layers" if repeat > 1 else ""
            dim_text = f"d = {hidden}  ·  {attn}{ffn}{rpt}"
        elif node.type == NodeType.OUTPUT_HEAD and hidden:
            dim_text = f"d = {hidden}  →  vocab logits"
        else:
            dim_text = f"d = {hidden}" if hidden else ""

        if param_count > 0:
            block_total = param_count * repeat if repeat > 1 else param_count
            dim_text += f"\n{_fmt_params(block_total)}"

        if dim_text:
            scene.add(TextAnnotation(
                text=dim_text,
                x=_BASE_X + _W + 0.55, y=y + h / 2, z=_D / 2,
                font_size=style.font_size - 1.0,
                color="#444444",
                anchor="start",
            ))

        if prev_id is not None:
            scene.add(FlowArrow(
                src_id=prev_id,
                dst_id=node.id,
                src_anchor="top", dst_anchor="bottom",
                routing="over",
                clamp_silhouette=False,
                style=StyleSpec(edge_color=style.edge_color, edge_width=2.5),
            ))

        prev_id = node.id
        y += h + _Y_STEP

    # ── Side annotations — all use anchor="start", left or below geometry ─
    mid_y = y / 2

    # "Forward pass ↑" — anchored to the LEFT of x=0, well clear of blocks
    scene.add(TextAnnotation(
        text="Forward pass ↑",
        x=_BASE_X - 1.8, y=mid_y, z=0.0,
        font_size=style.font_size,
        color="#666666",
        anchor="start",
    ))

    # "Input Tokens" — BELOW the diagram (y < 0)
    scene.add(TextAnnotation(
        text="▼  Input Tokens",
        x=_BASE_X + _W / 2, y=-1.2, z=_D / 2,
        font_size=style.font_size,
        color="#555555",
        anchor="middle",
    ))

    # "Logits / Output" — ABOVE the diagram (y > top of last block)
    scene.add(TextAnnotation(
        text="▲  Logits / Output",
        x=_BASE_X + _W / 2, y=y + 0.5, z=_D / 2,
        font_size=style.font_size,
        color="#555555",
        anchor="middle",
    ))

    # ── Total parameter count (bottom-right, clear of the block column) ──
    if total_params > 0:
        scene.add(TextAnnotation(
            text=f"Total  {_fmt_params(total_params)}",
            x=_BASE_X + _W + 0.55, y=-1.0, z=0.0,
            font_size=style.font_size - 1.0,
            color="#999999",
            anchor="start",
        ))

    return scene

