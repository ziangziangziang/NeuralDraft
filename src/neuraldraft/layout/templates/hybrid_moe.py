"""Hybrid dense/MoE decoder template.

Designed for modern LLMs that mix dense transformer blocks with sparse MoE
blocks in the same decoder stack.
"""

from __future__ import annotations

from neuraldraft.core.primitives import Bracket, Cuboid, FlowArrow, OperatorNode, Scene, Stack, StyleSpec, TextAnnotation
from neuraldraft.ingestors.graph import LogicalGraph
from neuraldraft.styles.base import StyleSheet

_W = 2.0
_H = 1.0
_D = 1.0


def _spec(style: StyleSheet, color: str) -> StyleSpec:
    return StyleSpec(
        face_color=color,
        edge_color=style.edge_color,
        edge_width=style.line_width,
        label_font_size=style.font_size,
        label_color=style.text_color,
    )


def build_from_params(
    dense_layers: int = 12,
    moe_layers: int = 36,
    num_experts: int = 16,
    top_k: int = 2,
    hidden_size: int = 4096,
    *,
    style: StyleSheet,
) -> Scene:
    palette = style.face_palette
    embed_color = palette[0] if palette else "#a8c8e8"
    dense_color = palette[1] if len(palette) > 1 else "#f4a261"
    moe_color = palette[2] if len(palette) > 2 else "#a2d2a4"
    router_color = palette[3] if len(palette) > 3 else "#d4a5d4"
    head_color = palette[6] if len(palette) > 6 else "#e8c4a8"

    scene = Scene()
    scene.add(Cuboid("Embed", 0.0, 0.0, 0.0, _W, _H, _D, _spec(style, embed_color), id="embedding"))
    dense_base = Cuboid("", 3.0, 0.0, 0.0, _W, _H * 1.15, _D, _spec(style, dense_color), id="dense_stack")
    scene.add(Stack(dense_base, repeat_n=dense_layers, visible_copies=2, label_format=f"× {dense_layers}", id="dense_stack"))

    scene.add(Cuboid(f"Router\n(top-{top_k})", 6.0, 0.0, 0.0, _W, _H, _D, _spec(style, router_color), id="router"))
    moe_base = Cuboid("", 9.0, 0.0, 0.0, _W, _H * 1.15, _D, _spec(style, moe_color), id="moe_stack")
    scene.add(Stack(moe_base, repeat_n=moe_layers, visible_copies=3, label_format=f"× {moe_layers}", id="moe_stack"))
    scene.add(OperatorNode(
        "⊕", 12.0, 0.5, _D / 2, radius=18,
        style=StyleSpec(face_color="#ffffff", edge_color=style.edge_color, edge_width=1.4, label_font_size=15),
        id="combine",
    ))
    scene.add(Cuboid("LM Head", 13.6, 0.0, 0.0, _W, _H, _D, _spec(style, head_color), id="head"))

    for src, dst in (
        ("embedding", "dense_stack"),
        ("dense_stack", "router"),
        ("router", "moe_stack"),
        ("moe_stack", "combine"),
        ("combine", "head"),
    ):
        scene.add(FlowArrow(src, dst, routing="over", style=StyleSpec(edge_color=style.edge_color, edge_width=1.2)))

    scene.add(TextAnnotation(
        f"{num_experts} experts · top-{top_k} active\nd = {hidden_size}",
        8.8, -1.0, _D / 2,
        font_size=style.font_size - 1, color="#666666", anchor="middle",
    ))
    scene.add(Bracket(
        "Dense region", 2.8, -0.5, 0.0, 5.1, -0.5, 0.0,
        offset=18, side="left", font_size=style.font_size, color=style.text_color,
    ))
    scene.add(Bracket(
        "Sparse MoE region", 5.9, -0.5, 0.0, 12.2, -0.5, 0.0,
        offset=18, side="right", font_size=style.font_size, color=style.text_color,
    ))
    return scene


def build(graph: LogicalGraph, style: StyleSheet) -> Scene:
    dense_layers = 12
    moe_layers = 36
    num_experts = 16
    top_k = 2
    hidden = 4096
    for node in graph.nodes:
        kind = node.meta.get("block_kind", "")
        if "dense" in kind:
            dense_layers = node.meta.get("repeat", dense_layers)
        if "moe" in kind:
            moe_layers = node.meta.get("repeat", moe_layers)
        if node.meta.get("num_experts"):
            num_experts = node.meta["num_experts"]
        if node.meta.get("num_experts_per_tok"):
            top_k = node.meta["num_experts_per_tok"]
        if node.meta.get("hidden_size"):
            hidden = node.meta["hidden_size"]
    return build_from_params(dense_layers, moe_layers, num_experts, top_k, hidden, style=style)

