"""SSM/attention hybrid architecture template.

For Mamba/Mamba-2/Gated-Delta style models, sequence-mixing blocks are shown
as first-class mixers adjacent to attention blocks instead of masquerading as
ordinary self-attention.
"""

from __future__ import annotations

from neuraldraft.core.primitives import Cuboid, FlowArrow, Scene, Stack, StyleSpec, TextAnnotation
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
    ssm_layers: int = 24,
    attention_layers: int = 8,
    hidden_size: int = 2048,
    *,
    style: StyleSheet,
) -> Scene:
    palette = style.face_palette
    embed_color = palette[0] if palette else "#a8c8e8"
    ssm_color = palette[2] if len(palette) > 2 else "#a2d2a4"
    attn_color = palette[1] if len(palette) > 1 else "#f4a261"
    head_color = palette[6] if len(palette) > 6 else "#e8c4a8"
    scene = Scene()

    scene.add(Cuboid("Embed", 0.0, 0.0, 0.0, _W, _H, _D, _spec(style, embed_color), id="embedding"))
    ssm_base = Cuboid("", 3.2, 0.0, 0.0, _W, _H * 1.2, _D, _spec(style, ssm_color), id="ssm_mixer")
    scene.add(Stack(ssm_base, repeat_n=ssm_layers, visible_copies=3, label_format=f"× {ssm_layers}", id="ssm_mixer"))
    attn_base = Cuboid("", 6.5, 0.0, 1.1, _W, _H * 1.2, _D, _spec(style, attn_color), id="attention_refresh")
    scene.add(Stack(attn_base, repeat_n=attention_layers, visible_copies=2, label_format=f"× {attention_layers}", id="attention_refresh"))
    scene.add(Cuboid("LM Head", 9.8, 0.0, 0.0, _W, _H, _D, _spec(style, head_color), id="head"))

    for src, dst in (
        ("embedding", "ssm_mixer"),
        ("ssm_mixer", "attention_refresh"),
        ("attention_refresh", "head"),
    ):
        scene.add(FlowArrow(src, dst, routing="over", style=StyleSpec(edge_color=style.edge_color, edge_width=1.2)))

    scene.add(TextAnnotation(
        f"state-space sequence mixing\nd = {hidden_size}",
        4.2, -1.3, _D / 2,
        font_size=style.font_size - 1, color="#666666", anchor="middle",
    ))
    return scene


def build(graph: LogicalGraph, style: StyleSheet) -> Scene:
    ssm_layers = 24
    attn_layers = 8
    hidden = 2048
    for node in graph.nodes:
        kind = node.meta.get("block_kind", "")
        if "ssm" in kind:
            ssm_layers = node.meta.get("repeat", ssm_layers)
        elif "attention" in kind:
            attn_layers = node.meta.get("repeat", attn_layers)
        hidden = node.meta.get("hidden_size", hidden)
    return build_from_params(ssm_layers, attn_layers, hidden, style=style)

