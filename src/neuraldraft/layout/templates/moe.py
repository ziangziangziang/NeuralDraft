"""MoE (Mixture of Experts) architecture template.

For small expert counts (≤ _MAX_SHOWN_EXPERTS) every expert is drawn
explicitly — active ones as solid Cuboids, inactive as GhostBlocks.

For large expert counts (> _MAX_SHOWN_EXPERTS, e.g. 128) the column is
abbreviated:

  [E1]  active   ┐  n_top slots (= min(top_k, 3))
  [E2]  active   ┘
  [⋮ ]  ellipsis    1 ghost slot with "⋮" label
  [EN]  ghost      n_bot slots (last experts, inactive)

A TextAnnotation beside the column reads e.g.
  "128 experts  ·  top-2 active"

Visual strategy: left-to-right computation flow.
  Input → Router → [Expert fan-out along y-axis] → ⊕ (weighted sum) → Output

Arrows use Manhattan (axis-aligned) routing:
  • Router→Expert: horizontal to midpoint column, then vertical to expert row,
    then horizontal to expert left face.
  • Expert→⊕:     horizontal to midpoint column, then vertical to ⊕ y-level,
    then horizontal to the ⊕ circle edge.
  • Straight horizontal for Input→Router and ⊕→Output (same y-level).

Active (selected) experts are solid Cuboids; inactive ones are GhostBlocks.
The aggregation junction is an OperatorNode rendered as a billboarded ⊕ circle.

Layout (x-axis = computation direction):

  x=0       x=3.5     x=7.0     x=11.2    x=13.5
  [Input] → [Router]  [E1]  ──┐
                        [E2]  ─┤→ ⊕ → [Output]
                        ...   ─┤
                        [En] ──┘
"""

from __future__ import annotations

from neuraldraft.core.primitives import (
    Cuboid, FlowArrow, GhostBlock, OperatorNode, Scene, StyleSpec, TextAnnotation,
)
from neuraldraft.ingestors.graph import LogicalGraph, NodeType
from neuraldraft.styles.base import StyleSheet

# When num_experts exceeds this, switch to the abbreviated column layout.
_MAX_SHOWN_EXPERTS = 8
# Number of "closing" ghost experts shown at the bottom in abbreviated mode.
_ABBREV_N_BOT = 2


_H = 1.0          # block height (y)
_D = 1.0          # block depth (z)
_BLOCK_W = 2.0    # input / router / output block width
_EXPERT_W = 1.8   # expert block width
_EXPERT_SLOT = 1.5   # y-spacing between expert centre lines

# x positions (left edges of blocks, except OperatorNode which is a centre)
_X_INPUT = 0.0
_X_ROUTER = 3.5
_X_EXPERTS = 7.0       # left edge of all expert blocks
_X_COMBINE = 11.2      # 3D x-centre of the ⊕ OperatorNode
_X_OUTPUT = 12.8       # left edge of output block


def build_from_params(
    num_experts: int,
    top_k: int,
    style: StyleSheet,
    hidden_size: int = 768,
) -> Scene:
    """Build a left-to-right MoE scene.

    Args:
        num_experts: Total number of expert feed-forward networks.
        top_k: How many experts are selected per token (rendered as solid blocks).
        style: Visual style.
        hidden_size: Hidden dimension — controls router/input block height scaling.

    Returns:
        A :class:`~neuraldraft.core.primitives.Scene`.
    """
    palette = style.face_palette
    input_color  = palette[0] if palette else "#a8c8e8"
    router_color = palette[3] if len(palette) > 3 else "#d4a5d4"
    expert_color = palette[1] if len(palette) > 1 else "#f4a261"
    ghost_color  = palette[5] if len(palette) > 5 else "#b5cfe8"
    combine_color = palette[2] if len(palette) > 2 else "#a2d2a4"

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

    def _arrow_spec(active: bool) -> StyleSpec:
        return StyleSpec(
            edge_color=style.edge_color if active else "#aaaaaa",
            edge_width=1.5 if active else 0.8,
            dash_array=None if active else "3 3",
        )

    scene = Scene()
    top_k = min(top_k, num_experts)  # guard against top_k > num_experts
    abbreviate = num_experts > _MAX_SHOWN_EXPERTS

    # ------------------------------------------------------------------
    # Input block
    # ------------------------------------------------------------------
    scene.add(Cuboid(
        label="Input",
        x=_X_INPUT, y=-_H / 2, z=0.0,
        w=_BLOCK_W, h=_H, d=_D,
        style=_spec(input_color),
        id="input",
    ))

    # ------------------------------------------------------------------
    # Router block
    # ------------------------------------------------------------------
    scene.add(Cuboid(
        label="Router\n(softmax)",
        x=_X_ROUTER, y=-_H / 2, z=0.0,
        w=_BLOCK_W, h=_H, d=_D,
        style=_spec(router_color),
        id="router",
    ))

    # Input → Router (straight horizontal, same y-centre)
    scene.add(FlowArrow(
        src_id="input", dst_id="router",
        routing="over",
        style=StyleSpec(edge_color=style.edge_color, edge_width=1.2),
    ))

    # ------------------------------------------------------------------
    # Expert column — full or abbreviated
    # ------------------------------------------------------------------
    active_expert_ids: list[str] = []  # ids of experts that wire to ⊕

    if not abbreviate:
        # ── Full layout: one slot per expert ─────────────────────────
        total_span = (num_experts - 1) * _EXPERT_SLOT
        start_y = -total_span / 2

        for i in range(num_experts):
            yc = start_y + i * _EXPERT_SLOT
            y_bottom = yc - _H / 2
            eid = f"expert_{i}"
            is_active = i < top_k

            if is_active:
                scene.add(Cuboid(
                    label=f"E{i + 1}",
                    x=_X_EXPERTS, y=y_bottom, z=0.0,
                    w=_EXPERT_W, h=_H, d=_D,
                    style=_spec(expert_color),
                    id=eid,
                ))
                active_expert_ids.append(eid)
            else:
                scene.add(GhostBlock(
                    label=f"E{i + 1}",
                    x=_X_EXPERTS, y=y_bottom, z=0.0,
                    w=_EXPERT_W, h=_H, d=_D,
                    ghost_style="wireframe",
                    style=_spec(ghost_color, ghost=True),
                    id=eid,
                ))
            scene.add(FlowArrow(
                src_id="router", dst_id=eid,
                routing="over",
                style=_arrow_spec(is_active),
            ))

    else:
        # Abbreviated layout (via universal abbreviation utility)
        from neuraldraft.layout.abbreviation import build_abbreviated_column

        _n_bot = _ABBREV_N_BOT
        col = build_abbreviated_column(
            total=num_experts,
            n_shown=top_k,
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
            caption=f"{num_experts} experts total  \u00b7  top-{top_k} activated",
        )
        for prim in col.primitives:
            scene.add(prim)
        active_expert_ids = list(col.shown_ids)

        # Router -> active experts
        for eid in active_expert_ids:
            scene.add(FlowArrow(
                src_id="router", dst_id=eid,
                routing="over",
                style=_arrow_spec(active=True),
            ))

    # ------------------------------------------------------------------
    # Combine ⊕ OperatorNode
    # ------------------------------------------------------------------
    op_style = StyleSpec(
        face_color=combine_color,
        edge_color=style.edge_color,
        edge_width=style.line_width * 1.2,
        label_font_size=style.font_size * 1.6,
        label_color=style.text_color,
    )
    scene.add(OperatorNode(
        symbol="\u2295",          # ⊕
        x=_X_COMBINE, y=0.0, z=_D / 2,
        radius=20.0,
        style=op_style,
        id="combine",
    ))

    # Active experts → ⊕
    for eid in active_expert_ids:
        scene.add(FlowArrow(
            src_id=eid,
            dst_id="combine",
            routing="over",
            style=StyleSpec(edge_color=style.edge_color, edge_width=1.0),
        ))

    # ------------------------------------------------------------------
    # Output block
    # ------------------------------------------------------------------
    scene.add(Cuboid(
        label="Output",
        x=_X_OUTPUT, y=-_H / 2, z=0.0,
        w=_BLOCK_W, h=_H, d=_D,
        style=_spec(input_color),
        id="output",
    ))

    # ⊕ → Output (straight horizontal)
    scene.add(FlowArrow(
        src_id="combine", dst_id="output",
        routing="over",
        style=StyleSpec(edge_color=style.edge_color, edge_width=1.2),
    ))

    return scene


def build(graph: LogicalGraph, style: StyleSheet) -> Scene:
    """Build a MoE scene from a :class:`~neuraldraft.ingestors.graph.LogicalGraph`."""
    num_experts = 8
    top_k = 2
    hidden_size = 768
    for node in graph.nodes:
        if node.meta.get("num_experts"):
            num_experts = node.meta["num_experts"]
        if node.meta.get("num_experts_per_tok"):
            top_k = node.meta["num_experts_per_tok"]
        if node.meta.get("hidden_size"):
            hidden_size = node.meta["hidden_size"]
    return build_from_params(num_experts, top_k, style, hidden_size)
