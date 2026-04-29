"""Video diffusion architecture template.

Shows latent video patching, temporal/spatial attention lanes, text
conditioning, and frame decoding.
"""

from __future__ import annotations

from neuraldraft.core.primitives import Cuboid, FlowArrow, OperatorNode, Scene, Stack, StyleSpec, TextAnnotation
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
    num_layers: int = 24,
    hidden_size: int = 2048,
    frames: int = 16,
    *,
    style: StyleSheet,
) -> Scene:
    palette = style.face_palette
    video_color = palette[0] if palette else "#a8c8e8"
    spatial_color = palette[1] if len(palette) > 1 else "#f4a261"
    temporal_color = palette[2] if len(palette) > 2 else "#a2d2a4"
    text_color = palette[3] if len(palette) > 3 else "#d4a5d4"
    out_color = palette[6] if len(palette) > 6 else "#e8c4a8"
    scene = Scene()

    scene.add(Cuboid("Video\nLatents", 0.0, 0.0, 0.0, _W, _H, _D, _spec(style, video_color), id="video_latents"))
    scene.add(Cuboid("Patchify", 3.0, 0.0, 0.0, _W, _H, _D, _spec(style, video_color), id="patchify"))
    scene.add(Cuboid("Text\nCondition", 3.0, 2.0, 1.2, _W, _H, _D, _spec(style, text_color), id="text_condition"))
    spatial = Cuboid("", 6.2, -0.7, 0.0, _W, _H, _D, _spec(style, spatial_color), id="spatial_attn")
    temporal = Cuboid("", 6.2, 0.9, 1.2, _W, _H, _D, _spec(style, temporal_color), id="temporal_attn")
    scene.add(Stack(spatial, repeat_n=num_layers, visible_copies=2, label_format=f"× {num_layers}", id="spatial_attn"))
    scene.add(Stack(temporal, repeat_n=num_layers, visible_copies=2, label_format=f"× {num_layers}", id="temporal_attn"))
    scene.add(OperatorNode(
        "∥", 9.5, 0.6, 0.8, radius=18,
        style=StyleSpec(face_color="#ffffff", edge_color=style.edge_color, edge_width=1.4, label_font_size=15),
        id="merge",
    ))
    scene.add(Cuboid("Decode\nFrames", 11.0, 0.0, 0.0, _W, _H, _D, _spec(style, out_color), id="decode_frames"))

    for src, dst in (
        ("video_latents", "patchify"),
        ("patchify", "spatial_attn"),
        ("patchify", "temporal_attn"),
        ("text_condition", "spatial_attn"),
        ("text_condition", "temporal_attn"),
        ("spatial_attn", "merge"),
        ("temporal_attn", "merge"),
        ("merge", "decode_frames"),
    ):
        scene.add(FlowArrow(src, dst, routing="over", style=StyleSpec(edge_color=style.edge_color, edge_width=1.0)))

    scene.add(TextAnnotation(
        f"{frames} frames · d = {hidden_size}",
        6.8, -1.6, _D / 2,
        font_size=style.font_size - 1, color="#666666", anchor="middle",
    ))
    return scene


def build(graph: LogicalGraph, style: StyleSheet) -> Scene:
    layers = 24
    hidden = 2048
    for node in graph.nodes:
        layers = node.meta.get("repeat", layers)
        hidden = node.meta.get("hidden_size", hidden)
    return build_from_params(layers, hidden, style=style)

