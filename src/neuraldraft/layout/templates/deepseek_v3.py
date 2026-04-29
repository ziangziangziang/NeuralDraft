"""DeepSeek V3 architecture template.

DeepSeek V3 combines Multi-head Latent Attention (MLA) with Mixture of
Experts (MoE) using shared + routed experts.

Visual strategy: left-to-right computation flow with an abbreviated expert
column showing the shared expert and routed experts.

Layout::

  x=0       x=3.5     x=6.5     x=9.0                x=13.5    x=15.5
  [Embed] -> [MLA] -> [Router]   [Shared Exp]  -+
                                  [E1]          -|-> (+) -> [Head]
                                  [E2]          -|
                                  ...           -|
                                  [EN]          -+

A Bracket annotation marks the MLA-Combine span with "x N layers".
"""

from __future__ import annotations

from neuraldraft.core.primitives import (
    Bracket,
    Cuboid,
    FlowArrow,
    GhostBlock,
    OperatorNode,
    Scene,
    StyleSpec,
    TextAnnotation,
)
from neuraldraft.ingestors.graph import LogicalGraph
from neuraldraft.layout.abbreviation import build_abbreviated_column
from neuraldraft.styles.base import StyleSheet

_H = 1.0
_D = 1.0
_BLOCK_W = 2.0
_EXPERT_W = 1.8
_EXPERT_SLOT = 1.5

_X_EMBED = 0.0
_X_MLA = 3.5
_X_ROUTER = 6.5
_X_EXPERTS = 9.0
_X_COMBINE = 13.5
_X_HEAD = 15.5

# Abbreviation thresholds
_MAX_SHOWN_EXPERTS = 8
_ABBREV_N_BOT = 2


def build_from_params(
    num_layers: int = 61,
    num_experts: int = 256,
    num_shared_experts: int = 1,
    top_k: int = 8,
    hidden_size: int = 7168,
    *,
    style: StyleSheet,
) -> Scene:
    """Build a DeepSeek V3 architecture scene.

    Args:
        num_layers: Number of transformer blocks.
        num_experts: Number of routed experts per MoE layer.
        num_shared_experts: Number of shared (always-active) experts.
        top_k: Routed experts activated per token.
        hidden_size: Model hidden dimension.
        style: Visual style.

    Returns:
        A :class:`~neuraldraft.core.primitives.Scene`.
    """
    palette = style.face_palette
    embed_color = palette[0] if palette else "#a8c8e8"
    mla_color = palette[1] if len(palette) > 1 else "#f4a261"
    router_color = palette[3] if len(palette) > 3 else "#d4a5d4"
    expert_color = palette[2] if len(palette) > 2 else "#a2d2a4"
    shared_color = palette[4] if len(palette) > 4 else "#f6c9a0"
    ghost_color = palette[5] if len(palette) > 5 else "#b5cfe8"
    combine_color = palette[7] if len(palette) > 7 else "#c8e6c9"
    head_color = palette[6] if len(palette) > 6 else "#e8c4a8"

    def _spec(color: str, ghost: bool = False) -> StyleSpec:
        return StyleSpec(
            face_color=color,
            edge_color=style.edge_color,
            edge_width=style.line_width,
            label_font_size=style.font_size,
            label_color=style.text_color,
            opacity=0.38 if ghost else 1.0,
            dash_array="4 2" if ghost else None,
        )

    def _arrow(active: bool = True) -> StyleSpec:
        return StyleSpec(
            edge_color=style.edge_color if active else "#aaaaaa",
            edge_width=1.5 if active else 0.8,
            dash_array=None if active else "3 3",
        )

    scene = Scene()
    top_k = min(top_k, num_experts)
    abbreviate = num_experts > _MAX_SHOWN_EXPERTS

    # -- Embedding -----------------------------------------------------
    scene.add(Cuboid(
        label="Embedding",
        x=_X_EMBED, y=-_H / 2, z=0.0,
        w=_BLOCK_W, h=_H, d=_D,
        style=_spec(embed_color),
        id="embedding",
    ))

    # -- MLA block -----------------------------------------------------
    scene.add(Cuboid(
        label="MLA\n(compressed KV)",
        x=_X_MLA, y=-_H / 2, z=0.0,
        w=_BLOCK_W, h=_H, d=_D,
        style=_spec(mla_color),
        id="mla",
    ))
    scene.add(FlowArrow(
        src_id="embedding", dst_id="mla", routing="over",
        style=StyleSpec(edge_color=style.edge_color, edge_width=1.2),
    ))

    # -- Router --------------------------------------------------------
    scene.add(Cuboid(
        label=f"Router\n(top-{top_k})",
        x=_X_ROUTER, y=-_H / 2, z=0.0,
        w=_BLOCK_W, h=_H, d=_D,
        style=_spec(router_color),
        id="router",
    ))
    scene.add(FlowArrow(
        src_id="mla", dst_id="router", routing="over",
        style=StyleSpec(edge_color=style.edge_color, edge_width=1.2),
    ))

    # -- Expert column -------------------------------------------------
    active_ids: list[str] = []

    if abbreviate:
        n_shown = min(top_k, 3)
        _n_bot = _ABBREV_N_BOT
        col = build_abbreviated_column(
            total=num_experts,
            n_shown=n_shown,
            x=_X_EXPERTS,
            y_center=0.0,
            slot_spacing=_EXPERT_SLOT,
            block_w=_EXPERT_W,
            block_h=_H,
            block_d=_D,
            n_closing=_ABBREV_N_BOT,
            label_fn=lambda i: f"E{i + 1}",
            closing_label_fn=lambda j, tot: f"E{tot - _n_bot + j + 1}",
            active_style=_spec(expert_color),
            ghost_style=_spec(ghost_color, ghost=True),
            id_prefix="expert",
            caption=(
                f"{num_experts} routed (top-{top_k})"
                + (f"  +  {num_shared_experts} shared" if num_shared_experts else "")
            ),
        )
        for prim in col.primitives:
            scene.add(prim)
        active_ids.extend(col.shown_ids)

        for eid in col.shown_ids:
            scene.add(FlowArrow(
                src_id="router", dst_id=eid, routing="over",
                style=_arrow(active=True),
            ))

        shared_y = col.y_extent[1] + _EXPERT_SLOT * 0.5
    else:
        total_span = (num_experts - 1) * _EXPERT_SLOT
        start_y = -total_span / 2
        for i in range(num_experts):
            yc = start_y + i * _EXPERT_SLOT
            eid = f"expert_{i}"
            is_active = i < top_k
            if is_active:
                scene.add(Cuboid(
                    label=f"E{i + 1}", x=_X_EXPERTS, y=yc - _H / 2, z=0.0,
                    w=_EXPERT_W, h=_H, d=_D, style=_spec(expert_color), id=eid,
                ))
                active_ids.append(eid)
            else:
                scene.add(GhostBlock(
                    label=f"E{i + 1}", x=_X_EXPERTS, y=yc - _H / 2, z=0.0,
                    w=_EXPERT_W, h=_H, d=_D, ghost_style="wireframe",
                    style=_spec(ghost_color, ghost=True), id=eid,
                ))
            scene.add(FlowArrow(
                src_id="router", dst_id=eid, routing="over",
                style=_arrow(is_active),
            ))
        shared_y = start_y + num_experts * _EXPERT_SLOT

    # Shared expert(s) — always active, bypasses router
    for s in range(num_shared_experts):
        sid = f"shared_expert_{s}"
        scene.add(Cuboid(
            label=f"Shared E{s + 1}" if num_shared_experts > 1 else "Shared\nExpert",
            x=_X_EXPERTS, y=shared_y + s * _EXPERT_SLOT - _H / 2, z=0.0,
            w=_EXPERT_W, h=_H, d=_D,
            style=_spec(shared_color),
            id=sid,
        ))
        active_ids.append(sid)
        scene.add(FlowArrow(
            src_id="mla", dst_id=sid, routing="over",
            style=_arrow(active=True),
        ))

    # -- Combine node --------------------------------------------------
    scene.add(OperatorNode(
        symbol="\u2295",
        x=_X_COMBINE, y=0.0, z=_D / 2,
        radius=20.0,
        style=StyleSpec(
            face_color=combine_color,
            edge_color=style.edge_color,
            edge_width=style.line_width * 1.2,
            label_font_size=style.font_size * 1.6,
            label_color=style.text_color,
        ),
        id="combine",
    ))
    for eid in active_ids:
        scene.add(FlowArrow(
            src_id=eid, dst_id="combine", routing="over",
            style=StyleSpec(edge_color=style.edge_color, edge_width=1.0),
        ))

    # -- LM Head -------------------------------------------------------
    scene.add(Cuboid(
        label="LM Head",
        x=_X_HEAD, y=-_H / 2, z=0.0,
        w=_BLOCK_W, h=_H, d=_D,
        style=_spec(head_color),
        id="head",
    ))
    scene.add(FlowArrow(
        src_id="combine", dst_id="head", routing="over",
        style=StyleSpec(edge_color=style.edge_color, edge_width=1.2),
    ))

    # -- Layer count bracket -------------------------------------------
    scene.add(Bracket(
        label=f"\u00d7 {num_layers}",
        x1=_X_MLA + _BLOCK_W / 2, y1=-_H, z1=0.0,
        x2=_X_COMBINE, y2=-_H, z2=0.0,
        offset=25.0,
        side="right",
        font_size=11.0,
        color=style.text_color,
    ))

    return scene


def build(graph: LogicalGraph, style: StyleSheet) -> Scene:
    """Build a DeepSeek V3 scene from a :class:`~neuraldraft.ingestors.graph.LogicalGraph`."""
    num_layers = 61
    num_experts = 256
    num_shared = 1
    top_k = 8
    hidden = 7168
    for node in graph.nodes:
        if node.meta.get("num_hidden_layers"):
            num_layers = node.meta["num_hidden_layers"]
        if node.meta.get("num_experts"):
            num_experts = node.meta["num_experts"]
        if node.meta.get("num_shared_experts"):
            num_shared = node.meta["num_shared_experts"]
        if node.meta.get("num_experts_per_tok"):
            top_k = node.meta["num_experts_per_tok"]
        if node.meta.get("hidden_size"):
            hidden = node.meta["hidden_size"]
    return build_from_params(
        num_layers=num_layers,
        num_experts=num_experts,
        num_shared_experts=num_shared,
        top_k=top_k,
        hidden_size=hidden,
        style=style,
    )
