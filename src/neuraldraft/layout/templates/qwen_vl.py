"""Qwen VL (Vision-Language) architecture template.

Qwen VL is a multimodal model with a ViT vision encoder, a visual adapter,
and a Qwen LLM decoder.  Vision tokens are concatenated with text tokens
before feeding into the LLM.

Visual strategy: Two input tracks (image, text) merging via a concat
junction into a single LLM decoder track.

Layout::

    [Image Input]         [Text Input]
         |                     |
    [ViT Encoder x L_v]  [Token Embed]
         |                     |
    [Visual Adapter]           |
         |                     |
         +---- [Concat] ------+
                   |
          [LLM Decoder x L_t]
                   |
              [LM Head]
"""

from __future__ import annotations

from neuraldraft.core.primitives import (
    Cuboid,
    FlowArrow,
    OperatorNode,
    Scene,
    Stack,
    StyleSpec,
)
from neuraldraft.ingestors.graph import LogicalGraph
from neuraldraft.styles.base import StyleSheet

_H = 0.9
_D = 1.0
_W = 1.8
_TRACK_GAP = 4.0
_Y_STEP = 1.6


def build_from_params(
    num_vit_layers: int = 32,
    num_llm_layers: int = 32,
    vit_hidden: int = 1024,
    llm_hidden: int = 4096,
    *,
    style: StyleSheet,
) -> Scene:
    """Build a Qwen VL architecture scene.

    Args:
        num_vit_layers: Number of ViT encoder blocks.
        num_llm_layers: Number of LLM decoder blocks.
        vit_hidden: ViT hidden dimension.
        llm_hidden: LLM hidden dimension.
        style: Visual style.

    Returns:
        A :class:`~neuraldraft.core.primitives.Scene`.
    """
    palette = style.face_palette
    img_color = palette[0] if palette else "#a8c8e8"
    vit_color = palette[1] if len(palette) > 1 else "#f4a261"
    adapter_color = palette[3] if len(palette) > 3 else "#d4a5d4"
    text_color = palette[4] if len(palette) > 4 else "#f6c9a0"
    embed_color = palette[5] if len(palette) > 5 else "#b5cfe8"
    concat_color = palette[2] if len(palette) > 2 else "#a2d2a4"
    llm_color = palette[7] if len(palette) > 7 else "#c8e6c9"
    head_color = palette[6] if len(palette) > 6 else "#e8c4a8"

    img_x = 0.0
    text_x = _TRACK_GAP
    merged_x = _TRACK_GAP / 2 - _W / 2

    def _spec(color: str) -> StyleSpec:
        return StyleSpec(
            face_color=color,
            edge_color=style.edge_color,
            edge_width=style.line_width,
            label_font_size=style.font_size,
            label_color=style.text_color,
        )

    scene = Scene()
    y = 6 * _Y_STEP  # start high, build downward

    # -- Image track ---------------------------------------------------
    scene.add(Cuboid(
        label="Image\nInput", id="img_input",
        x=img_x, y=y, z=0.0, w=_W, h=_H, d=_D, style=_spec(img_color),
    ))

    y_vit = y - _Y_STEP
    vit_base = Cuboid(
        label="ViT\nEncoder", id="vit_encoder",
        x=img_x, y=y_vit, z=0.0, w=_W, h=_H, d=_D, style=_spec(vit_color),
    )
    if num_vit_layers > 1:
        scene.add(Stack(
            block=vit_base, repeat_n=num_vit_layers,
            visible_copies=3, label_format=f"\u00d7 {num_vit_layers}",
            id="vit_encoder",
        ))
    else:
        scene.add(vit_base)
    scene.add(FlowArrow(
        src_id="img_input", dst_id="vit_encoder", routing="over",
        style=StyleSpec(edge_color=style.edge_color, edge_width=1.2),
    ))

    y_adapter = y_vit - _Y_STEP
    scene.add(Cuboid(
        label="Visual\nAdapter", id="adapter",
        x=img_x, y=y_adapter, z=0.0, w=_W, h=_H, d=_D, style=_spec(adapter_color),
    ))
    scene.add(FlowArrow(
        src_id="vit_encoder", dst_id="adapter", routing="over",
        style=StyleSpec(edge_color=style.edge_color, edge_width=1.2),
    ))

    # -- Text track ----------------------------------------------------
    scene.add(Cuboid(
        label="Text\nInput", id="text_input",
        x=text_x, y=y, z=0.0, w=_W, h=_H, d=_D, style=_spec(text_color),
    ))

    y_embed = y - _Y_STEP
    scene.add(Cuboid(
        label="Token\nEmbed", id="text_embed",
        x=text_x, y=y_embed, z=0.0, w=_W, h=_H, d=_D, style=_spec(embed_color),
    ))
    scene.add(FlowArrow(
        src_id="text_input", dst_id="text_embed", routing="over",
        style=StyleSpec(edge_color=style.edge_color, edge_width=1.2),
    ))

    # -- Concat junction -----------------------------------------------
    y_concat = y_adapter - _Y_STEP
    scene.add(OperatorNode(
        symbol="\u2225",  # parallel lines = concatenation
        x=merged_x + _W / 2, y=y_concat + _H / 2, z=_D / 2,
        radius=20.0,
        style=StyleSpec(
            face_color=concat_color,
            edge_color=style.edge_color,
            edge_width=style.line_width * 1.2,
            label_font_size=style.font_size * 1.6,
            label_color=style.text_color,
        ),
        id="concat",
    ))
    scene.add(FlowArrow(
        src_id="adapter", dst_id="concat", routing="under",
        style=StyleSpec(edge_color=style.edge_color, edge_width=1.2),
    ))
    scene.add(FlowArrow(
        src_id="text_embed", dst_id="concat", routing="under",
        style=StyleSpec(edge_color=style.edge_color, edge_width=1.2),
    ))

    # -- LLM Decoder ---------------------------------------------------
    y_llm = y_concat - _Y_STEP
    llm_base = Cuboid(
        label="LLM\nDecoder", id="llm_decoder",
        x=merged_x, y=y_llm, z=0.0, w=_W, h=_H, d=_D, style=_spec(llm_color),
    )
    if num_llm_layers > 1:
        scene.add(Stack(
            block=llm_base, repeat_n=num_llm_layers,
            visible_copies=3, label_format=f"\u00d7 {num_llm_layers}",
            id="llm_decoder",
        ))
    else:
        scene.add(llm_base)
    scene.add(FlowArrow(
        src_id="concat", dst_id="llm_decoder", routing="over",
        style=StyleSpec(edge_color=style.edge_color, edge_width=1.2),
    ))

    # -- LM Head -------------------------------------------------------
    y_head = y_llm - _Y_STEP
    scene.add(Cuboid(
        label="LM Head", id="head",
        x=merged_x, y=y_head, z=0.0, w=_W, h=_H, d=_D, style=_spec(head_color),
    ))
    scene.add(FlowArrow(
        src_id="llm_decoder", dst_id="head", routing="over",
        style=StyleSpec(edge_color=style.edge_color, edge_width=1.2),
    ))

    return scene


def build(graph: LogicalGraph, style: StyleSheet) -> Scene:
    """Build a Qwen VL scene from a :class:`~neuraldraft.ingestors.graph.LogicalGraph`."""
    num_vit = 32
    num_llm = 32
    vit_h = 1024
    llm_h = 4096
    for node in graph.nodes:
        if node.meta.get("num_vit_layers"):
            num_vit = node.meta["num_vit_layers"]
        if node.meta.get("num_llm_layers"):
            num_llm = node.meta["num_llm_layers"]
        if node.meta.get("vit_hidden_size"):
            vit_h = node.meta["vit_hidden_size"]
        if node.meta.get("hidden_size"):
            llm_h = node.meta["hidden_size"]
    return build_from_params(
        num_vit_layers=num_vit,
        num_llm_layers=num_llm,
        vit_hidden=vit_h,
        llm_hidden=llm_h,
        style=style,
    )
