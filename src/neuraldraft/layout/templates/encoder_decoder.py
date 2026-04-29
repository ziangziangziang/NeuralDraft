"""Encoder-decoder architecture template.

Renders T5/BART-style models as two vertical stacks with cross-attention
bridges from encoder memory to decoder blocks.
"""

from __future__ import annotations

from neuraldraft.core.primitives import Bracket, Cuboid, FlowArrow, Scene, Stack, StyleSpec, TextAnnotation
from neuraldraft.ingestors.graph import LogicalGraph
from neuraldraft.styles.base import StyleSheet

_W = 2.0
_H = 1.0
_D = 1.0
_X_ENCODER = 0.0
_X_DECODER = 4.2


def _spec(style: StyleSheet, color: str) -> StyleSpec:
    return StyleSpec(
        face_color=color,
        edge_color=style.edge_color,
        edge_width=style.line_width,
        label_font_size=style.font_size,
        label_color=style.text_color,
    )


def build_from_params(
    num_encoder_layers: int = 6,
    num_decoder_layers: int = 6,
    hidden_size: int = 768,
    *,
    style: StyleSheet,
) -> Scene:
    palette = style.face_palette
    embed_color = palette[0] if palette else "#a8c8e8"
    enc_color = palette[1] if len(palette) > 1 else "#f4a261"
    dec_color = palette[2] if len(palette) > 2 else "#a2d2a4"
    head_color = palette[6] if len(palette) > 6 else "#e8c4a8"
    scene = Scene()

    scene.add(Cuboid("Src Embed", _X_ENCODER, -1.6, 0.0, _W, _H, _D, _spec(style, embed_color), id="encoder_embed"))
    enc_base = Cuboid("", _X_ENCODER, 0.0, 0.0, _W, _H * 1.25, _D, _spec(style, enc_color), id="encoder_stack")
    scene.add(Stack(enc_base, repeat_n=num_encoder_layers, visible_copies=3, label_format=f"× {num_encoder_layers}", id="encoder_stack"))
    scene.add(Cuboid("Memory", _X_ENCODER, 2.2, 0.0, _W, _H, _D, _spec(style, enc_color), id="encoder_memory"))

    scene.add(Cuboid("Tgt Embed", _X_DECODER, -1.6, 0.0, _W, _H, _D, _spec(style, embed_color), id="decoder_embed"))
    dec_base = Cuboid("", _X_DECODER, 0.0, 0.0, _W, _H * 1.25, _D, _spec(style, dec_color), id="decoder_stack")
    scene.add(Stack(dec_base, repeat_n=num_decoder_layers, visible_copies=3, label_format=f"× {num_decoder_layers}", id="decoder_stack"))
    scene.add(Cuboid("LM Head", _X_DECODER, 2.2, 0.0, _W, _H, _D, _spec(style, head_color), id="lm_head"))

    for src, dst in (
        ("encoder_embed", "encoder_stack"),
        ("encoder_stack", "encoder_memory"),
        ("decoder_embed", "decoder_stack"),
        ("decoder_stack", "lm_head"),
    ):
        scene.add(FlowArrow(src, dst, routing="over", style=StyleSpec(edge_color=style.edge_color, edge_width=1.2)))

    scene.add(FlowArrow(
        "encoder_memory", "decoder_stack",
        label="cross-attn",
        routing="over",
        style=StyleSpec(edge_color=style.edge_color, edge_width=1.4, dash_array="4 2"),
    ))
    scene.add(TextAnnotation(
        f"d = {hidden_size}", _X_DECODER + _W + 0.5, 0.6, _D / 2,
        font_size=style.font_size - 1, color="#666666", anchor="start",
    ))
    scene.add(Bracket(
        "Encoder", _X_ENCODER, -0.3, 0.0, _X_ENCODER + _W, 1.6, 0.0,
        offset=20, side="left", font_size=style.font_size, color=style.text_color,
    ))
    scene.add(Bracket(
        "Decoder + Cross-Attn", _X_DECODER, -0.3, 0.0, _X_DECODER + _W, 1.6, 0.0,
        offset=20, side="right", font_size=style.font_size, color=style.text_color,
    ))
    return scene


def build(graph: LogicalGraph, style: StyleSheet) -> Scene:
    enc_layers = 6
    dec_layers = 6
    hidden = 768
    for node in graph.nodes:
        kind = node.meta.get("block_kind", "")
        if "encoder" in kind:
            enc_layers = node.meta.get("repeat", enc_layers)
        elif "decoder" in kind:
            dec_layers = node.meta.get("repeat", dec_layers)
        hidden = node.meta.get("hidden_size", hidden)
    return build_from_params(enc_layers, dec_layers, hidden, style=style)

