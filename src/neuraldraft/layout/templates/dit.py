"""Single-stream Diffusion Transformer (DiT) architecture template.

Renders the macro-level pipeline of original DiT (Peebles & Xie, 2022) and
compatible single-stream variants (SiT, PixArt-α/Σ, etc.):

  Patchify → Timestep Embed → [× N DiT Blocks] → Final LN → Unpatchify

Each DiT block is drawn as a single Cuboid (or Stack when N > 1) with a
dashed conditioning arrow from the timestep embedding block representing the
adaLN-Zero scale/shift modulation.

The conditioning track sits to the right of the main stack, connected to every
block level via ``FlowArrow(routing="over", is_skip=True)``.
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

# ──────────────────────────────────────────────────────────────────────────────
# Layout constants
# ──────────────────────────────────────────────────────────────────────────────
_W = 2.0          # block width (x)
_H = 1.1          # base block height (y)
_D = 1.2          # block depth (z)
_Y_STEP = 1.7     # vertical gap between successive blocks

# Conditioning track (timestep embed + adaLN arrows) lives to the right
_COND_X_OFFSET = 3.5   # x-offset of conditioning column from main stack
_COND_W = 1.6
_COND_D = 1.0

_REF_PARAMS = 7_000_000   # parameter count for height normalization


# ──────────────────────────────────────────────────────────────────────────────
# Public builders
# ──────────────────────────────────────────────────────────────────────────────

def build(graph: LogicalGraph, style: StyleSheet) -> Scene:
    """Build a DiT macro scene from a :class:`~neuraldraft.ingestors.graph.LogicalGraph`.

    Nodes with ``type == NodeType.PATCH_EMBED`` are placed at the bottom,
    ``NodeType.TIMESTEP_EMBED`` / ``NodeType.CONDITIONING`` nodes form the
    conditioning column on the right, ``NodeType.ATTENTION`` or ``NodeType.LINEAR``
    nodes with ``meta["repeat"] > 1`` become the stacked DiT blocks, and
    ``NodeType.OUTPUT_HEAD`` closes the stack at the top.

    Args:
        graph: Logical graph produced by an ingestor or
               :func:`~neuraldraft.ingestors.hf_config.from_config_dict`.
        style: Visual style preset.

    Returns:
        A fully populated :class:`~neuraldraft.core.primitives.Scene`.
    """
    palette = style.face_palette

    # ── Collect nodes by role ─────────────────────────────────────────────
    patch_nodes: list = []
    cond_nodes: list = []
    body_nodes: list = []
    head_nodes: list = []

    try:
        ordered = graph.topological_order()
    except RuntimeError:
        ordered = list(graph.nodes)

    for node in ordered:
        if node.type == NodeType.PATCH_EMBED:
            patch_nodes.append(node)
        elif node.type in (NodeType.TIMESTEP_EMBED, NodeType.CONDITIONING, NodeType.MODULATION):
            cond_nodes.append(node)
        elif node.type == NodeType.OUTPUT_HEAD:
            head_nodes.append(node)
        elif node.type in (NodeType.NORM,) and not body_nodes and not head_nodes:
            # LN before blocks goes with the block body
            body_nodes.append(node)
        else:
            body_nodes.append(node)

    # If the graph has no typed nodes (manually constructed), treat everything
    # with repeat > 1 as the transformer body, and assume the rest are IO.
    if not patch_nodes and not head_nodes and not cond_nodes:
        patch_nodes = [n for n in ordered if "patch" in n.label.lower() or "embed" in n.label.lower()]
        cond_nodes = [n for n in ordered if "time" in n.label.lower() or "cond" in n.label.lower()]
        head_nodes = [n for n in ordered if "head" in n.label.lower() or "unpatch" in n.label.lower()]
        body_nodes = [n for n in ordered if n not in patch_nodes + cond_nodes + head_nodes]

    # Merge conditioning nodes into a single column if there are multiple
    # (e.g. "Timestep Embed" + "Class Embed").
    return _build_scene(patch_nodes, cond_nodes, body_nodes, head_nodes, palette, style)


def build_from_params(
    num_dit_blocks: int,
    hidden_size: int = 1152,
    num_heads: int = 16,
    patch_size: int = 2,
    in_channels: int = 4,
    out_channels: int = 8,
    num_classes: int = 1000,
    style: StyleSheet | None = None,
) -> Scene:
    """Build a DiT scene directly from architectural hyperparameters.

    This is the primary entry point for producing a diagram without a
    pre-built :class:`~neuraldraft.ingestors.graph.LogicalGraph`.

    Args:
        num_dit_blocks: Total number of DiT transformer blocks (depth).
        hidden_size: Token embedding dimension.
        num_heads: Number of self-attention heads.
        patch_size: Patchify kernel size (pixels per patch edge).
        in_channels: Number of noisy latent channels fed into patchify.
        out_channels: Number of output channels predicted per patch.
        num_classes: Class-conditioning vocabulary size (set 0 to omit).
        style: Visual style; defaults to ``paper_isometric`` if None.

    Returns:
        A :class:`~neuraldraft.core.primitives.Scene`.
    """
    from neuraldraft.styles.base import get_style
    if style is None:
        style = get_style("paper_isometric")

    palette = style.face_palette

    # ── Sizing ─────────────────────────────────────────────────────────────
    # Parameter count for one DiT block:
    #   Self-Attn (Q,K,V,O): 4 × hidden²
    #   FFN (2-layer MLP, 4× expansion): 2 × hidden × 4 × hidden = 8 × hidden²
    #   adaLN-Zero MLP: 2 × hidden × 6 × hidden ≈ 12 × hidden²  (approx)
    block_params = (4 + 8) * hidden_size * hidden_size

    h_scale = max(0.5, min(math.sqrt(block_params / _REF_PARAMS), 3.5))
    block_h = _H * h_scale

    scene = Scene()
    y = 0.0

    def _spec(color: str) -> StyleSpec:
        return StyleSpec(
            face_color=color,
            edge_color=style.edge_color,
            edge_width=style.line_width,
            label_font_size=style.font_size,
            label_color=style.text_color,
        )

    patch_color = palette[8] if len(palette) > 8 else "#ffd6a5"
    ts_color    = palette[9] if len(palette) > 9 else "#caffbf"
    dit_color   = palette[1] if len(palette) > 1 else "#f4a261"
    ln_color    = palette[3] if len(palette) > 3 else "#d4a5d4"
    head_color  = palette[6] if len(palette) > 6 else "#e8c4a8"

    # ── 1. Patchify ────────────────────────────────────────────────────────
    patch_h = _H * 0.7
    patch = Cuboid(
        label="Patchify",
        x=0.0, y=y, z=0.0,
        w=_W, h=patch_h, d=_D,
        style=_spec(patch_color),
        id="patchify",
        xlabel=f"p={patch_size}",
        zlabel=f"C={in_channels}",
    )
    scene.add(patch)
    scene.add(TextAnnotation(
        text=f"patch_size={patch_size}×{patch_size}\n{in_channels}ch → {hidden_size}d",
        x=_W + 0.2, y=y + patch_h / 2, z=_D / 2,
        font_size=8.0, color="#888", anchor="start",
    ))
    y += patch_h + _Y_STEP * 0.6

    # ── 2. Timestep + class conditioning column (right track) ──────────────
    cond_x = _COND_X_OFFSET
    cond_y_base = y

    ts_embed = Cuboid(
        label="Timestep\nEmbed",
        x=cond_x, y=cond_y_base, z=0.0,
        w=_COND_W, h=_H * 0.8, d=_COND_D,
        style=_spec(ts_color),
        id="ts_embed",
    )
    scene.add(ts_embed)
    last_cond_id = "ts_embed"
    cond_top_y = cond_y_base + _H * 0.8

    if num_classes > 0:
        cls_y = cond_y_base + _H * 0.8 + _Y_STEP * 0.45
        cls_embed = Cuboid(
            label="Class\nEmbed",
            x=cond_x, y=cls_y, z=0.0,
            w=_COND_W, h=_H * 0.7, d=_COND_D,
            style=_spec(palette[11] if len(palette) > 11 else "#bde0fe"),
            id="cls_embed",
        )
        scene.add(cls_embed)
        scene.add(FlowArrow(
            src_id="ts_embed", dst_id="cls_embed",
            routing="over",
            style=StyleSpec(edge_color="#888", edge_width=0.8),
        ))
        last_cond_id = "cls_embed"
        cond_top_y = cls_y + _H * 0.7

    # connect patchify → ts_embed (timestep is computed in parallel with patch tokens)
    scene.add(FlowArrow(
        src_id="patchify", dst_id="ts_embed",
        src_anchor="out", dst_anchor="in",
        routing="over",
        style=StyleSpec(edge_color="#aaa", edge_width=0.8, dash_array="3 2"),
        label="t", label_placement="above",
    ))

    # ── 3. DiT blocks ──────────────────────────────────────────────────────
    dit_block_base = Cuboid(
        label=f"DiT Block\n(d={hidden_size}, h={num_heads})",
        x=0.0, y=y, z=0.0,
        w=_W, h=block_h, d=_D,
        style=_spec(dit_color),
        id="dit_blocks",
    )
    if num_dit_blocks > 1:
        dit_prim = Stack(
            block=dit_block_base,
            repeat_n=num_dit_blocks,
            visible_copies=3,
            label_format=f"× {num_dit_blocks}",
            id="dit_blocks",
        )
    else:
        dit_prim = dit_block_base
    scene.add(dit_prim)

    # Arrow: patchify → dit_blocks
    scene.add(FlowArrow(
        src_id="patchify", dst_id="dit_blocks",
        routing="over",
        style=StyleSpec(edge_color=style.edge_color, edge_width=1.2),
    ))

    # Conditioning arrow: ts_embed (or cls_embed) → dit_blocks (adaLN-Zero modulation)
    scene.add(FlowArrow(
        src_id=last_cond_id, dst_id="dit_blocks",
        src_anchor="out", dst_anchor="right",
        routing="over",
        is_skip=True,
        label="γ, β",
        label_placement="above",
        style=StyleSpec(
            edge_color="#e67e22",
            edge_width=1.0,
            dash_array="5 3",
        ),
    ))

    y += block_h + _Y_STEP * 0.7

    # Layer repeat bracket on the right of the blocks
    scene.add(Bracket(
        label=f"× {num_dit_blocks} blocks",
        x1=0.0, y1=0.0, z1=_D,
        x2=0.0, y2=y - _Y_STEP * 0.7, z2=_D,
        offset=28.0, side="left",
        font_size=9.5, color="#666",
    ))

    # ── 4. Final LayerNorm ─────────────────────────────────────────────────
    ln_h = _H * 0.55
    final_ln = Cuboid(
        label="Final LN",
        x=0.0, y=y, z=0.0,
        w=_W, h=ln_h, d=_D,
        style=_spec(ln_color),
        id="final_ln",
    )
    scene.add(final_ln)
    scene.add(FlowArrow(
        src_id="dit_blocks", dst_id="final_ln",
        routing="over",
        style=StyleSpec(edge_color=style.edge_color, edge_width=1.2),
    ))
    y += ln_h + _Y_STEP * 0.55

    # ── 5. Linear prediction head ──────────────────────────────────────────
    head_h = _H * 0.65
    head = Cuboid(
        label="Linear\n(predict ε)",
        x=0.0, y=y, z=0.0,
        w=_W, h=head_h, d=_D,
        style=_spec(head_color),
        id="linear_head",
        xlabel=f"{out_channels}ch",
    )
    scene.add(head)
    scene.add(FlowArrow(
        src_id="final_ln", dst_id="linear_head",
        routing="over",
        style=StyleSpec(edge_color=style.edge_color, edge_width=1.2),
    ))
    y += head_h + _Y_STEP * 0.55

    # ── 6. Unpatchify ──────────────────────────────────────────────────────
    unpatch_h = _H * 0.65
    unpatch = Cuboid(
        label="Unpatchify",
        x=0.0, y=y, z=0.0,
        w=_W, h=unpatch_h, d=_D,
        style=_spec(patch_color),
        id="unpatchify",
        xlabel=f"p={patch_size}",
    )
    scene.add(unpatch)
    scene.add(FlowArrow(
        src_id="linear_head", dst_id="unpatchify",
        routing="over",
        style=StyleSpec(edge_color=style.edge_color, edge_width=1.2),
    ))

    # ── Parameter annotation ───────────────────────────────────────────────
    total_dit_params = num_dit_blocks * block_params
    if total_dit_params >= 1_000_000_000:
        param_str = f"{total_dit_params / 1e9:.1f}B params (DiT blocks)"
    else:
        param_str = f"{total_dit_params / 1e6:.0f}M params (DiT blocks)"

    scene.add(TextAnnotation(
        text=param_str,
        x=_W + 0.2, y=0.0, z=0.0,
        font_size=8.0, color="#aaa", anchor="start",
    ))

    return scene


# ──────────────────────────────────────────────────────────────────────────────
# Internal scene assembler used by build()
# ──────────────────────────────────────────────────────────────────────────────

def _build_scene(
    patch_nodes: list,
    cond_nodes: list,
    body_nodes: list,
    head_nodes: list,
    palette: list[str],
    style: StyleSheet,
) -> Scene:
    """Assemble a scene from pre-categorised node lists."""
    scene = Scene()
    y = 0.0

    def _spec(color: str) -> StyleSpec:
        return StyleSpec(
            face_color=color,
            edge_color=style.edge_color,
            edge_width=style.line_width,
            label_font_size=style.font_size,
            label_color=style.text_color,
        )

    def _h_for_node(node) -> float:
        pc = node.meta.get("param_count", 0)
        if pc > 0:
            return _H * max(0.5, min(math.sqrt(pc / _REF_PARAMS), 3.5))
        hidden = node.meta.get("hidden_size", 768)
        return _H * max(0.6, min(hidden / 768, 2.5))

    patch_color = palette[8]  if len(palette) > 8  else "#ffd6a5"
    ts_color    = palette[9]  if len(palette) > 9  else "#caffbf"
    dit_color   = palette[1]  if len(palette) > 1  else "#f4a261"
    ln_color    = palette[3]  if len(palette) > 3  else "#d4a5d4"
    head_color  = palette[6]  if len(palette) > 6  else "#e8c4a8"

    prev_id: str | None = None

    # ── Patchify (bottom) ─────────────────────────────────────────────────
    for node in patch_nodes:
        h = _h_for_node(node)
        prim = Cuboid(
            label=node.label, x=0.0, y=y, z=0.0,
            w=_W, h=h, d=_D,
            style=_spec(patch_color),
            id=node.id,
        )
        scene.add(prim)
        if prev_id:
            scene.add(FlowArrow(src_id=prev_id, dst_id=node.id, routing="over",
                                style=StyleSpec(edge_color=style.edge_color, edge_width=1.2)))
        prev_id = node.id
        y += h + _Y_STEP * 0.6

    # ── Conditioning column (right track) ─────────────────────────────────
    cond_x = _COND_X_OFFSET
    cond_prev: str | None = None
    last_cond_id: str | None = None
    for node in cond_nodes:
        h = _h_for_node(node) * 0.85
        color = ts_color if node.type == NodeType.TIMESTEP_EMBED else (
            palette[11] if len(palette) > 11 else "#bde0fe"
        )
        prim = Cuboid(
            label=node.label,
            x=cond_x, y=y - _Y_STEP * 0.3, z=0.0,
            w=_COND_W, h=h, d=_COND_D,
            style=_spec(color),
            id=node.id,
        )
        scene.add(prim)
        if cond_prev:
            scene.add(FlowArrow(src_id=cond_prev, dst_id=node.id, routing="over",
                                style=StyleSpec(edge_color="#aaa", edge_width=0.8)))
        cond_prev = node.id
        last_cond_id = node.id

    # ── Body (DiT blocks) ─────────────────────────────────────────────────
    body_start_y = y
    for node in body_nodes:
        repeat = node.meta.get("repeat", 1)
        h = _h_for_node(node)
        color = {
            NodeType.NORM: ln_color,
            NodeType.ATTENTION: dit_color,
        }.get(node.type, dit_color)

        spec = _spec(color)
        if repeat > 1:
            base = Cuboid(label=node.label, x=0.0, y=y, z=0.0,
                          w=_W, h=h, d=_D, style=spec, id=node.id)
            prim = Stack(block=base, repeat_n=repeat, visible_copies=3,
                         label_format=f"× {repeat}", id=node.id)
        else:
            prim = Cuboid(label=node.label, x=0.0, y=y, z=0.0,
                          w=_W, h=h, d=_D, style=spec, id=node.id)
        scene.add(prim)

        if prev_id:
            scene.add(FlowArrow(src_id=prev_id, dst_id=node.id, routing="over",
                                style=StyleSpec(edge_color=style.edge_color, edge_width=1.2)))

        # Conditioning modulation arrow from timestep embed
        if last_cond_id and repeat > 1:
            scene.add(FlowArrow(
                src_id=last_cond_id, dst_id=node.id,
                src_anchor="out", dst_anchor="right",
                routing="over", is_skip=True,
                label="γ, β", label_placement="above",
                style=StyleSpec(edge_color="#e67e22", edge_width=1.0, dash_array="5 3"),
            ))

        prev_id = node.id
        y += h + _Y_STEP

    # ── Output head (top) ─────────────────────────────────────────────────
    for node in head_nodes:
        h = _h_for_node(node)
        prim = Cuboid(
            label=node.label, x=0.0, y=y, z=0.0,
            w=_W, h=h, d=_D,
            style=_spec(head_color),
            id=node.id,
        )
        scene.add(prim)
        if prev_id:
            scene.add(FlowArrow(src_id=prev_id, dst_id=node.id, routing="over",
                                style=StyleSpec(edge_color=style.edge_color, edge_width=1.2)))
        prev_id = node.id
        y += h + _Y_STEP

    return scene
