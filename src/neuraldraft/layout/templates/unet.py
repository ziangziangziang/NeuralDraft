"""U-Net architecture template.

Visual strategy: Classic "U" shape with skip connections.

  Enc1  ─────────────────────────── Dec1
    Enc2  ─────────────────────── Dec2
      Enc3  ────────────────── Dec3
          [Bottleneck / Bridge]

Skip connections are drawn as dashed FlowArrows crossing the gap.
Encoder arm goes left-to-right down, decoder arm mirrors on the right.
For a 2D isometric view, we use x-axis spread and y-axis depth.
"""

from __future__ import annotations

from neuraldraft.core.primitives import Cuboid, FlowArrow, GhostBlock, Scene, StyleSpec
from neuraldraft.ingestors.graph import LogicalGraph, NodeType
from neuraldraft.styles.base import StyleSheet


_H = 1.0
_D = 1.2
_X_STEP = 3.2   # horizontal gap between encoder and decoder per level
_Y_STEP = 1.8   # vertical step per depth level

# Z-axis separation: encoder near, decoder further from viewer
_Z_ENCODER = 0.0
_Z_BOTTLENECK = 0.75
_Z_DECODER = 1.5


def build_from_levels(
    num_levels: int,
    base_channels: int,
    style: StyleSheet,
) -> Scene:
    """Build a U-Net scene.

    Args:
        num_levels: Number of encoder/decoder stages (e.g. 4 for classic U-Net).
        base_channels: Channel count at the first (widest) level.
        style: Visual style.

    Returns:
        A :class:`~neuraldraft.core.primitives.Scene`.
    """
    palette = style.face_palette
    enc_color = palette[1] if len(palette) > 1 else "#f4a261"
    bottleneck_color = palette[3] if len(palette) > 3 else "#d4a5d4"
    dec_color = palette[2] if len(palette) > 2 else "#a2d2a4"
    skip_color = "#e74c3c"

    scene = Scene()

    # Layout math:
    # Encoder blocks: x progressively grows to the right, y decreases (down the U)
    # Decoder blocks: mirrored on the right side
    # Bottleneck: at the bottom center

    total_width = (num_levels) * _X_STEP
    center_x = total_width / 2

    encoder_ids: list[str] = []
    decoder_ids: list[str] = []

    def _w(level: int) -> float:
        # Wider at the top (more channels), narrower at the bottom
        return max(0.6, 2.5 - level * 0.3)

    def _spec(color: str) -> StyleSpec:
        return StyleSpec(
            face_color=color,
            edge_color=style.edge_color,
            edge_width=style.line_width,
            label_font_size=style.font_size,
            label_color=style.text_color,
        )

    prev_enc_id: str | None = None

    # Encoder arm (left side, going down and right)
    for lvl in range(num_levels):
        ch = base_channels * (2 ** lvl)
        w = _w(lvl)
        x = lvl * _X_STEP * 0.5
        y = -lvl * _Y_STEP
        bid = f"enc_{lvl}"
        b = Cuboid(label=f"Enc {lvl + 1}\n({ch}ch)", x=x, y=y, z=_Z_ENCODER, w=w, h=_H, d=_D, style=_spec(enc_color), id=bid)
        scene.add(b)
        if prev_enc_id is not None:
            scene.add(FlowArrow(src_id=prev_enc_id, dst_id=bid, routing="under",
                                style=StyleSpec(edge_color=style.edge_color, edge_width=1.2)))
        prev_enc_id = bid
        encoder_ids.append(bid)

    # Bottleneck
    bot_ch = base_channels * (2 ** num_levels)
    bot_x = num_levels * _X_STEP * 0.5
    bot_y = -num_levels * _Y_STEP
    bot_w = _w(num_levels)
    scene.add(Cuboid(
        label=f"Bottleneck\n({bot_ch}ch)", x=bot_x, y=bot_y, z=_Z_BOTTLENECK,
        w=bot_w, h=_H, d=_D, style=_spec(bottleneck_color), id="bottleneck",
    ))
    scene.add(FlowArrow(
        src_id=encoder_ids[-1], dst_id="bottleneck", routing="under",
        style=StyleSpec(edge_color=style.edge_color, edge_width=1.2),
    ))
    prev_dec_id = "bottleneck"

    # Decoder arm (right side, going up and right)
    for lvl in range(num_levels - 1, -1, -1):
        ch = base_channels * (2 ** lvl)
        w = _w(lvl)
        x = (num_levels + (num_levels - 1 - lvl)) * _X_STEP * 0.5 + _X_STEP
        y = -lvl * _Y_STEP
        bid = f"dec_{lvl}"
        b = Cuboid(label=f"Dec {lvl + 1}\n({ch}ch)", x=x, y=y, z=_Z_DECODER, w=w, h=_H, d=_D, style=_spec(dec_color), id=bid)
        scene.add(b)
        scene.add(FlowArrow(
            src_id=prev_dec_id, dst_id=bid, routing="over",
            style=StyleSpec(edge_color=style.edge_color, edge_width=1.2),
        ))
        # Skip connection from encoder
        skip_style = StyleSpec(edge_color=skip_color, edge_width=1.2, dash_array="5 3")
        scene.add(FlowArrow(
            src_id=encoder_ids[lvl], dst_id=bid, routing="over",
            label="skip", is_skip=True, style=skip_style,
        ))
        prev_dec_id = bid
        decoder_ids.append(bid)

    return scene


def build(graph: LogicalGraph, style: StyleSheet, num_levels: int = 4) -> Scene:
    """Build a U-Net scene from a :class:`~neuraldraft.ingestors.graph.LogicalGraph`.

    Uses ``num_levels`` if provided; defaults to 4.
    """
    base_channels = 64
    for node in graph.nodes:
        h = node.meta.get("hidden_size", 0)
        if h:
            base_channels = h
            break
    return build_from_levels(num_levels, base_channels, style)
