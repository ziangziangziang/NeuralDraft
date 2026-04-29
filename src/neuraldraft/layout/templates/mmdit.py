"""MMDiT (Multi-Modal Diffusion Transformer) template — Flux / SD3 style.

Visual strategy: Two parallel vertical columns (text stream left, image/latent
stream right) connected by horizontal "bridge" FlowArrows at Joint Attention layers.

  Text Track              Image/Latent Track
  ──────────              ──────────────────
  [Text Embed]            [Img Embed]
  [Text Block] ─── JA ─── [Img Block]
  [Text Block] ─── JA ─── [Img Block]
       ...                    ...
  [Text Block] ─── JA ─── [Img Block]
       └──────────[Output]──────┘
"""

from __future__ import annotations

from neuraldraft.core.primitives import Cuboid, FlowArrow, Scene, StyleSpec
from neuraldraft.ingestors.graph import LogicalGraph
from neuraldraft.styles.base import StyleSheet


_H = 0.9
_D = 1.0
_W = 1.8
_TRACK_GAP = 4.5   # horizontal distance between the two tracks
_Y_STEP = 1.6      # vertical spacing between joint attention layers

# Z-axis separation between text and image tracks
_Z_TEXT = 0.0
_Z_IMG = 1.5
_Z_OUTPUT = 0.75   # midpoint between the two tracks


def build_from_params(
    num_joint_layers: int,
    style: StyleSheet,
    text_hidden: int = 768,
    img_hidden: int = 1024,
) -> Scene:
    """Build an MMDiT dual-track scene.

    Args:
        num_joint_layers: Number of joint attention (cross-modal) layers.
        style: Visual style.
        text_hidden: Hidden dimension of the text stream.
        img_hidden: Hidden dimension of the image/latent stream.

    Returns:
        A :class:`~neuraldraft.core.primitives.Scene`.
    """
    palette = style.face_palette
    text_color = palette[1] if len(palette) > 1 else "#f4a261"
    img_color = palette[0] if palette else "#a8c8e8"
    joint_text_color = palette[3] if len(palette) > 3 else "#d4a5d4"
    joint_img_color = palette[4] if len(palette) > 4 else "#f6c9a0"
    embed_color = palette[5] if len(palette) > 5 else "#b5cfe8"
    output_color = palette[6] if len(palette) > 6 else "#e8c4a8"
    bridge_color = "#e74c3c"

    text_x = 0.0
    img_x = _TRACK_GAP

    def _spec(color: str) -> StyleSpec:
        return StyleSpec(
            face_color=color,
            edge_color=style.edge_color,
            edge_width=style.line_width,
            label_font_size=style.font_size,
            label_color=style.text_color,
        )

    scene = Scene()

    # Embedding blocks at the top
    y_top = num_joint_layers * _Y_STEP + 2.0
    scene.add(Cuboid(label="Text\nEmbed", id="text_embed",
                     x=text_x, y=y_top, z=_Z_TEXT, w=_W, h=_H, d=_D, style=_spec(embed_color)))
    scene.add(Cuboid(label="Img\nEmbed", id="img_embed",
                     x=img_x, y=y_top, z=_Z_IMG, w=_W, h=_H, d=_D, style=_spec(embed_color)))

    prev_text_id = "text_embed"
    prev_img_id = "img_embed"

    # Joint attention layers (stacked downward)
    for i in range(num_joint_layers):
        y = (num_joint_layers - 1 - i) * _Y_STEP
        t_id = f"text_block_{i}"
        v_id = f"img_block_{i}"

        scene.add(Cuboid(label=f"Text\nAttn {i + 1}", id=t_id,
                         x=text_x, y=y, z=_Z_TEXT, w=_W, h=_H, d=_D, style=_spec(joint_text_color)))
        scene.add(Cuboid(label=f"Img\nAttn {i + 1}", id=v_id,
                         x=img_x, y=y, z=_Z_IMG, w=_W, h=_H, d=_D, style=_spec(joint_img_color)))

        # Vertical flow in each track
        scene.add(FlowArrow(src_id=prev_text_id, dst_id=t_id, routing="over",
                            style=StyleSpec(edge_color=style.edge_color, edge_width=1.0)))
        scene.add(FlowArrow(src_id=prev_img_id, dst_id=v_id, routing="over",
                            style=StyleSpec(edge_color=style.edge_color, edge_width=1.0)))

        # Bridge arrow between the two tracks (Joint Attention)
        scene.add(FlowArrow(
            src_id=t_id, dst_id=v_id, routing="over",
            label="Joint Attn",
            style=StyleSpec(edge_color=bridge_color, edge_width=1.5),
        ))

        prev_text_id = t_id
        prev_img_id = v_id

    # Output block (merged)
    out_x = (text_x + img_x + _W) / 2 - _W / 2
    out_y = -_Y_STEP
    scene.add(Cuboid(label="Output\n(merged)", id="output",
                     x=out_x, y=out_y, z=_Z_OUTPUT, w=_W, h=_H, d=_D, style=_spec(output_color)))
    scene.add(FlowArrow(src_id=prev_text_id, dst_id="output", routing="under",
                        style=StyleSpec(edge_color=style.edge_color, edge_width=1.0)))
    scene.add(FlowArrow(src_id=prev_img_id, dst_id="output", routing="under",
                        style=StyleSpec(edge_color=style.edge_color, edge_width=1.0)))

    return scene


def build(graph: LogicalGraph, style: StyleSheet) -> Scene:
    """Build an MMDiT scene from a :class:`~neuraldraft.ingestors.graph.LogicalGraph`."""
    num_layers = 12
    text_hidden = 768
    img_hidden = 1024
    for node in graph.nodes:
        repeat = node.meta.get("repeat", 1)
        if repeat > 1:
            num_layers = repeat
        h = node.meta.get("hidden_size", 0)
        if h:
            img_hidden = h
    return build_from_params(num_layers, style, text_hidden, img_hidden)
