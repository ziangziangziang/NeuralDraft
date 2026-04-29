"""Micro layout — exploded view of a single neural network module.

Produces a detailed :class:`~neuraldraft.core.primitives.Scene` for one node
from the logical graph (e.g., a Transformer block), showing internal sub-modules
such as Q/K/V projections, attention, Layer Norm, and MLP.

**Layout conventions**

* Blocks are arranged along the **y-axis** (increasing y = higher in diagram).
* Arrows connect ``src_anchor="top"`` → ``dst_anchor="bottom"`` for vertical flow
  so the path degenerates to a straight upward line for same-x,z blocks.
* Q, K, V projections occupy **z-lanes** (same x/y, different z) so they render
  as visually parallel 3D columns rather than sequential steps.
* Residual addition is shown as an ``OperatorNode("⊕")`` rather than a Cuboid so
  it reads as a mathematical operation, not a computational block.
* Residual skip connections use ``routing="under"`` (dashed red arrow bypassing
  the self-attention or FFN sublayer).
"""

from __future__ import annotations

from neuraldraft.core.primitives import (
    Bracket,
    CompoundBlock,
    Cuboid,
    FlowArrow,
    OperatorNode,
    Scene,
    StyleSpec,
    TextAnnotation,
)
from neuraldraft.ingestors.graph import Node, NodeType
from neuraldraft.styles.base import StyleSheet


# ──────────────────────────────────────────────────────────────────────────────
# Layout constants
# ──────────────────────────────────────────────────────────────────────────────
_W = 2.0          # block width (x-axis)
_BASE_H = 0.85    # default block height
_FULL_D = 1.4     # full depth for LN/Attn/O/Down blocks (covers all z-lanes)
_QKV_D = 0.38     # depth of each Q/K/V z-lane slice
_QKV_Z = 0.50     # z-step between Q, K, V lanes
_FFN_D = 0.62     # depth of gate/up z-lane slice
_FFN_Z = 0.78     # z-step between gate and up lanes

_Y_STEP_LG = 1.25  # gap between major groups (LN → QKV)
_Y_STEP_SM = 0.90  # gap within groups (Q→Attn, gate/up→SwiGLU)
_OP_RADIUS = 18.0  # OperatorNode screen-pixel radius

# Center z used for full-depth blocks and operator nodes
_Z_CTR = _FULL_D / 2   # = 0.70


def _spec(color: str, style: StyleSheet, h: float | None = None) -> StyleSpec:
    return StyleSpec(
        face_color=color,
        edge_color=style.edge_color,
        edge_width=style.line_width,
        label_font_size=style.font_size,
        label_color=style.text_color,
    )


def _arrow(src: str, dst: str,
           src_anchor: str = "top", dst_anchor: str = "bottom",
           routing: str = "over",
           label: str = "", label_placement: str = "midpoint",
           is_skip: bool = False,
           edge_color: str = "#2c3e50",
           edge_width: float = 1.2,
           dash_array: str | None = None) -> FlowArrow:
    return FlowArrow(
        src_id=src, dst_id=dst,
        src_anchor=src_anchor, dst_anchor=dst_anchor,
        routing=routing,
        label=label, label_placement=label_placement,
        is_skip=is_skip,
        style=StyleSpec(edge_color=edge_color, edge_width=edge_width,
                        dash_array=dash_array),
    )


class MicroLayout:
    """Produces an exploded :class:`~neuraldraft.core.primitives.Scene` for one module.

    Supports Transformer block micro views with Pre-LN or Post-LN layout.
    Other node types fall back to a generic single-block view.

    Args:
        style: Visual style sheet.
        pre_ln: If True (default), use Pre-LayerNorm Transformer layout.
    """

    def __init__(self, style: StyleSheet, pre_ln: bool = True) -> None:
        self.style = style
        self.pre_ln = pre_ln

    def layout(self, node: Node) -> Scene:
        """Build the micro-view Scene for *node*.

        Args:
            node: The single :class:`~neuraldraft.ingestors.graph.Node` to expand.

        Returns:
            A :class:`~neuraldraft.core.primitives.Scene`.
        """
        if node.type in (NodeType.ATTENTION, NodeType.LINEAR):
            return self._transformer_block(node)
        return self._generic_block(node)

    # ------------------------------------------------------------------
    def _transformer_block(self, node: Node) -> Scene:
        """Pre-LN Transformer block — parallel Q/K/V + ⊕ residuals."""
        s = self.style
        p = s.face_palette
        norm_color  = p[3]  if len(p) > 3  else "#d4a5d4"
        attn_color  = p[1]  if len(p) > 1  else "#f4a261"
        mlp_color   = p[2]  if len(p) > 2  else "#a2d2a4"
        input_color = p[7]  if len(p) > 7  else "#c8e6c9"

        hidden  = node.meta.get("hidden_size", 768)
        n_q     = node.meta.get("num_heads", 12)
        n_kv    = node.meta.get("num_kv_heads", n_q)
        ffn_dim = node.meta.get("intermediate_size", hidden * 4)
        repeat  = node.meta.get("repeat", 1)
        gqa     = n_kv < n_q

        scene = Scene()
        y = 0.0

        def add(*prims) -> None:
            for p in prims:
                scene.add(p)

        # ── Title annotation ──────────────────────────────────────────
        add(TextAnnotation(
            text=f"Transformer Block  (d={hidden}, {n_q}Q/{n_kv}KV heads"
                 + (", GQA)" if gqa else ")"),
            x=_W / 2, y=y - 0.5, z=_Z_CTR,
            font_size=s.font_size + 1.0, color=s.text_color, anchor="middle",
        ))

        # ── Input marker ─────────────────────────────────────────────
        in_h = 0.30
        add(Cuboid(
            label="x  (input)",
            x=0.0, y=y, z=0.0,
            w=_W, h=in_h, d=_FULL_D,
            style=StyleSpec(
                face_color=input_color,
                edge_color=s.edge_color, edge_width=s.line_width,
                label_font_size=s.font_size, label_color=s.text_color,
                opacity=0.55,
            ),
            id="block_in",
            ylabel=f"d={hidden}",
        ))
        y += in_h + _Y_STEP_SM * 0.7

        # ══════════════════════════════════════════════════════════════
        # SELF-ATTENTION SUBLAYER
        # ══════════════════════════════════════════════════════════════

        # LN 1
        add(Cuboid(
            label="LayerNorm 1",
            x=0.0, y=y, z=0.0, w=_W, h=_BASE_H, d=_FULL_D,
            style=_spec(norm_color, s),
            id="ln1", ylabel=f"d={hidden}",
        ))
        y += _BASE_H + _Y_STEP_LG

        # Q / K / V projections — same y, different z (parallel columns)
        y_qkv = y
        q_label = f"Q Proj\n({n_q}h × {hidden // n_q})"
        k_label = f"K Proj\n({n_kv}h)" if gqa else f"K Proj\n({n_kv}h × {hidden // n_q})"
        v_label = f"V Proj\n({n_kv}h)" if gqa else f"V Proj\n({n_kv}h × {hidden // n_q})"
        add(
            Cuboid(label=q_label, x=0.0, y=y_qkv, z=0.0,
                   w=_W, h=_BASE_H, d=_QKV_D,
                   style=_spec(attn_color, s), id="q_proj"),
            Cuboid(label=k_label, x=0.0, y=y_qkv, z=_QKV_Z,
                   w=_W, h=_BASE_H, d=_QKV_D,
                   style=_spec(attn_color, s), id="k_proj"),
            Cuboid(label=v_label, x=0.0, y=y_qkv, z=_QKV_Z * 2,
                   w=_W, h=_BASE_H, d=_QKV_D,
                   style=_spec(attn_color, s), id="v_proj"),
        )
        # GQA annotation if applicable
        if gqa:
            add(TextAnnotation(
                text=f"GQA: {n_q}Q / {n_kv}KV",
                x=_W + 0.15, y=y_qkv + _BASE_H / 2, z=_QKV_Z,
                font_size=s.font_size - 2.0, color="#888", anchor="start",
            ))
        y += _BASE_H + _Y_STEP_LG

        # Scaled Dot-Product Attention
        add(Cuboid(
            label="Scaled Dot-Product Attention",
            x=0.0, y=y, z=0.0, w=_W, h=_BASE_H, d=_FULL_D,
            style=_spec(attn_color, s), id="attn",
            xlabel=f"softmax(QKᵀ/√{hidden // n_q})·V",
        ))
        y += _BASE_H + _Y_STEP_SM

        # Output projection
        add(Cuboid(
            label="O Proj",
            x=0.0, y=y, z=0.0, w=_W, h=_BASE_H, d=_FULL_D,
            style=_spec(attn_color, s), id="o_proj",
        ))
        y += _BASE_H + _Y_STEP_SM * 0.8

        # ⊕ Residual Add 1
        add1_y = y
        add(OperatorNode(
            symbol="⊕",
            x=_W / 2, y=add1_y, z=_Z_CTR,
            radius=_OP_RADIUS,
            style=StyleSpec(
                face_color="#ffffff", edge_color="#555",
                edge_width=1.5, label_font_size=16.0, label_color="#333",
            ),
            id="add1",
        ))
        add(TextAnnotation(
            text="+ residual",
            x=_W / 2 + _OP_RADIUS / 45 + 0.5, y=add1_y, z=_Z_CTR,
            font_size=s.font_size - 2.0, color="#888", anchor="start",
        ))
        y += 0.40 + _Y_STEP_SM * 0.6

        # ══════════════════════════════════════════════════════════════
        # FFN / MLP SUBLAYER
        # ══════════════════════════════════════════════════════════════

        # LN 2
        add(Cuboid(
            label="LayerNorm 2",
            x=0.0, y=y, z=0.0, w=_W, h=_BASE_H, d=_FULL_D,
            style=_spec(norm_color, s), id="ln2",
        ))
        y += _BASE_H + _Y_STEP_LG

        # gate + up projections — same y, different z (SwiGLU gating)
        y_ffn = y
        ffn_label = f"FFN dim={ffn_dim}"
        add(
            Cuboid(label=f"Gate Proj\n({ffn_label})",
                   x=0.0, y=y_ffn, z=0.0,
                   w=_W, h=_BASE_H, d=_FFN_D,
                   style=_spec(mlp_color, s), id="gate_proj"),
            Cuboid(label=f"Up Proj\n({ffn_label})",
                   x=0.0, y=y_ffn, z=_FFN_Z,
                   w=_W, h=_BASE_H, d=_FFN_D,
                   style=_spec(mlp_color, s), id="up_proj"),
        )
        add(TextAnnotation(
            text="(SwiGLU: parallel gate × up)",
            x=_W + 0.15, y=y_ffn + _BASE_H / 2, z=_FFN_Z / 2,
            font_size=s.font_size - 2.0, color="#888", anchor="start",
        ))
        y += _BASE_H + _Y_STEP_SM

        # ⊗ SwiGLU gate
        silu_y = y
        add(OperatorNode(
            symbol="⊗",
            x=_W / 2, y=silu_y, z=_Z_CTR,
            radius=_OP_RADIUS,
            style=StyleSpec(
                face_color="#fff8e1", edge_color="#e67e22",
                edge_width=1.5, label_font_size=16.0, label_color="#e67e22",
            ),
            id="silu",
        ))
        add(TextAnnotation(
            text="SiLU(gate) × up",
            x=_W / 2 + 0.5, y=silu_y, z=_Z_CTR,
            font_size=s.font_size - 2.0, color="#888", anchor="start",
        ))
        y += 0.40 + _Y_STEP_SM * 0.6

        # Down projection
        add(Cuboid(
            label="Down Proj",
            x=0.0, y=y, z=0.0, w=_W, h=_BASE_H, d=_FULL_D,
            style=_spec(mlp_color, s), id="down_proj",
            ylabel=f"d={hidden}",
        ))
        y += _BASE_H + _Y_STEP_SM * 0.8

        # ⊕ Residual Add 2
        add2_y = y
        add(OperatorNode(
            symbol="⊕",
            x=_W / 2, y=add2_y, z=_Z_CTR,
            radius=_OP_RADIUS,
            style=StyleSpec(
                face_color="#ffffff", edge_color="#555",
                edge_width=1.5, label_font_size=16.0, label_color="#333",
            ),
            id="add2",
        ))
        add(TextAnnotation(
            text="+ residual",
            x=_W / 2 + 0.5, y=add2_y, z=_Z_CTR,
            font_size=s.font_size - 2.0, color="#888", anchor="start",
        ))
        y += 0.40

        # Output annotation
        add(TextAnnotation(
            text=f"x̂  (output)  →  next block or LM head",
            x=_W / 2, y=y + 0.4, z=_Z_CTR,
            font_size=s.font_size - 1.0, color="#888", anchor="middle",
        ))

        # ══════════════════════════════════════════════════════════════
        # ARROWS
        # ══════════════════════════════════════════════════════════════
        # Design rationale:
        #   * clamp_silhouette=False on all direct vertical connections so the
        #     renderer doesn't force start/end to the same silhouette pixel.
        #   * Fan-out (LN→Q/K/V) and fan-in (Q/K/V→Attn): draw ONE representative
        #     arrow each; TextAnnotations explain the parallelism.  Drops 8 of
        #     18 previously overlapping arrows.
        #   * Skip/residual arrows use routing="under": renderer now routes them
        #     LEFT of the block column.  bypass_offset staggers the two bypasses.
        # ──────────────────────────────────────────────────────────────
        ec = s.edge_color

        def fwd(src: str, dst: str,
                src_anchor: str = "top", dst_anchor: str = "bottom",
                label: str = "", label_placement: str = "midpoint") -> FlowArrow:
            return FlowArrow(src_id=src, dst_id=dst,
                             src_anchor=src_anchor, dst_anchor=dst_anchor,
                             routing="over", label=label, label_placement=label_placement,
                             clamp_silhouette=False,
                             style=StyleSpec(edge_color=ec, edge_width=1.2))

        def skip(src: str, dst: str,
                 src_anchor: str = "top", dst_anchor: str = "bottom",
                 bypass_offset: float = 0.0) -> FlowArrow:
            return FlowArrow(src_id=src, dst_id=dst,
                             src_anchor=src_anchor, dst_anchor=dst_anchor,
                             routing="under", is_skip=True,
                             clamp_silhouette=False,
                             bypass_offset=bypass_offset,
                             style=StyleSpec(edge_color="#e74c3c", edge_width=1.0,
                                             dash_array="5 3"))

        # ── Self-attention sublayer ──
        add(fwd("block_in", "ln1"))

        # Skip 1: x bypasses the whole self-attention sublayer (leftmost lane)
        add(skip("block_in", "add1", src_anchor="top", dst_anchor="center"))

        # Fan-out LN1→Q (representative — K and V receive the same input)
        add(fwd("ln1", "q_proj",
                label="same input → K, V", label_placement="above"))

        # Fan-in: V→Attn (representative — Q and K also feed in)
        add(fwd("v_proj", "attn",
                label="Q, K, V → Attn", label_placement="above"))

        add(fwd("attn", "o_proj"))
        add(fwd("o_proj", "add1", dst_anchor="center"))

        # ── FFN sublayer ──
        add(fwd("add1", "ln2", src_anchor="center"))

        # Skip 2: x bypasses the whole FFN sublayer (second bypass lane, further left)
        add(skip("add1", "add2", src_anchor="center", dst_anchor="center",
                 bypass_offset=0.8))

        # Fan-out LN2→gate (representative — up receives the same input)
        add(fwd("ln2", "gate_proj",
                label="same input → up", label_placement="above"))

        # Gate→SiLU (representative — up also feeds in)
        add(fwd("gate_proj", "silu", dst_anchor="center",
                label="gate × up (SiLU)", label_placement="above"))

        add(fwd("silu", "down_proj", src_anchor="center"))
        add(fwd("down_proj", "add2", dst_anchor="center"))

        # Repeat bracket on the left (if this block repeats)
        if repeat > 1:
            scene.add(Bracket(
                label=f"× {repeat} layers",
                x1=0.0, y1=0.0, z1=0.0,
                x2=0.0, y2=add2_y, z2=0.0,
                offset=30.0, side="left",
                font_size=s.font_size - 1.0, color="#888",
            ))

        return scene

    def _generic_block(self, node: Node) -> Scene:
        """Fallback: render a single labeled block."""
        scene = Scene()
        face_color = self.style.face_palette[0] if self.style.face_palette else "#a8c8e8"
        scene.add(Cuboid(
            label=node.label,
            x=0.0, y=0.0, z=0.0,
            w=_W, h=_BASE_H, d=_FULL_D,
            style=_spec(face_color, self.style),
            id=node.id,
        ))
        return scene