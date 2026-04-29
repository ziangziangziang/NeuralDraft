"""VAE (Variational Autoencoder) template.

Visual strategy: "Funnel" — encoder blocks shrink from wide to narrow,
bottleneck is the thinnest block, decoder mirrors the encoder.

              [Input]
              [Enc 1]  wide
              [Enc 2]  medium
              [Bottleneck]  narrow  (latent dim label)
              [Dec 1]  medium
              [Dec 2]  wide
              [Output]
"""

from __future__ import annotations

from neuraldraft.core.primitives import Cuboid, FlowArrow, Scene, StyleSpec
from neuraldraft.ingestors.graph import LogicalGraph, Node, NodeType
from neuraldraft.styles.base import StyleSheet


_BASE_W = 3.0   # widest block width
_MIN_W = 0.8    # bottleneck width
_H = 1.0
_D = 1.2
_Y_STEP = 1.6
_X_CENTER = 0.0  # blocks are centered on x=0

# Z-axis separation for 3D tunnel effect
_Z_ENCODER = 0.0
_Z_BOTTLENECK = 0.5
_Z_DECODER = 1.0


def _centered_cuboid(
    label: str,
    block_id: str,
    y: float,
    w: float,
    face_color: str,
    style: StyleSheet,
    z: float = 0.0,
) -> Cuboid:
    x = _X_CENTER - w / 2
    return Cuboid(
        label=label, x=x, y=y, z=z,
        w=w, h=_H, d=_D,
        style=StyleSpec(
            face_color=face_color,
            edge_color=style.edge_color,
            edge_width=style.line_width,
            label_font_size=style.font_size,
            label_color=style.text_color,
        ),
        id=block_id,
    )


def build_from_dims(
    encoder_dims: list[int],
    latent_dim: int,
    style: StyleSheet,
    decoder_dims: list[int] | None = None,
) -> Scene:
    """Build a VAE funnel scene from explicit dimension lists.

    Args:
        encoder_dims: Hidden sizes of encoder layers, e.g. [512, 256, 128].
        latent_dim: Bottleneck latent dimension.
        style: Visual style.
        decoder_dims: Hidden sizes of decoder layers. Defaults to reversed encoder_dims.

    Returns:
        A :class:`~neuraldraft.core.primitives.Scene`.
    """
    if decoder_dims is None:
        decoder_dims = list(reversed(encoder_dims))

    palette = style.face_palette
    enc_color = palette[1] if len(palette) > 1 else "#f4a261"
    bottleneck_color = palette[3] if len(palette) > 3 else "#d4a5d4"
    dec_color = palette[2] if len(palette) > 2 else "#a2d2a4"

    max_dim = max(encoder_dims[0] if encoder_dims else latent_dim, latent_dim)
    scene = Scene()
    y = 0.0
    prev_id: str | None = None

    def add_block(label, bid, w, face, z=0.0):
        nonlocal y, prev_id
        b = _centered_cuboid(label, bid, y, w, face, style, z=z)
        scene.add(b)
        if prev_id is not None:
            scene.add(FlowArrow(
                src_id=prev_id, dst_id=bid, routing="over",
                style=StyleSpec(edge_color=style.edge_color, edge_width=1.2),
            ))
        prev_id = bid
        y += _H + _Y_STEP

    def _w(dim):
        return _MIN_W + (_BASE_W - _MIN_W) * (dim / max(max_dim, 1))

    for i, dim in enumerate(encoder_dims):
        add_block(f"Enc {i + 1}\n({dim})", f"enc_{i}", _w(dim), enc_color,
                 z=_Z_ENCODER)

    add_block(f"Bottleneck\n(z={latent_dim})", "bottleneck", _w(latent_dim), bottleneck_color,
             z=_Z_BOTTLENECK)

    for i, dim in enumerate(decoder_dims):
        add_block(f"Dec {i + 1}\n({dim})", f"dec_{i}", _w(dim), dec_color,
                 z=_Z_DECODER)

    return scene


def build(graph: LogicalGraph, style: StyleSheet) -> Scene:
    """Build a VAE scene from a :class:`~neuraldraft.ingestors.graph.LogicalGraph`.

    Falls back to a default 3-layer encoder/decoder with 64-dim bottleneck
    if the graph doesn't carry explicit dimension metadata.
    """
    enc_dims: list[int] = []
    dec_dims: list[int] = []
    latent_dim = 64

    for node in graph.nodes:
        hidden = node.meta.get("hidden_size", 0)
        if node.type == NodeType.VAE_ENCODER and hidden:
            enc_dims.append(hidden)
        elif node.type == NodeType.VAE_DECODER and hidden:
            dec_dims.append(hidden)
        elif node.type == NodeType.BOTTLENECK and hidden:
            latent_dim = hidden

    if not enc_dims:
        enc_dims = [512, 256, 128]
    if not dec_dims:
        dec_dims = list(reversed(enc_dims))

    return build_from_dims(enc_dims, latent_dim, style, dec_dims)
