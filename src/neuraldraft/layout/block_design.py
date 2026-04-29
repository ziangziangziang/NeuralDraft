"""Block design layout — left-to-right dataflow of one transformer block.

Reads a model structure dict (as produced by ``build_structure``) and renders
**one representative transformer block** in isometric 3D with a
**left-to-right** computation-graph layout.

Layout rules
------------
* Each **weight module** (Q/K/V/O projections, expert FFN, norms, router) is a
  :class:`~neuraldraft.core.primitives.Cuboid` sized to reflect its weight
  matrix shape:

  - **height** (*h*) ∝ ``log₂(out_features)``
  - **depth**  (*d*) ∝ ``log₂(in_features)``
  - **width**  (*w*) is a fixed constant per module type (keeps the flow
    readable).

* **Zero-param operations** (residual adds, expert aggregation) are represented
  as :class:`~neuraldraft.core.primitives.OperatorNode` "balls" with a symbol:
  ``⊕`` for element-wise add, ``⊗`` for attention or SwiGLU multiply,
  ``Σ`` for weighted-sum aggregation.

* **Parallel branches** — Q/K/V projections and expert gate/up projections are
  placed at the same x-position, stacked vertically with y-offsets **and offset
  in z** so each lane is visible at a unique depth.

* **MoE experts** — show a single representative expert (gate + up → ⊗ SwiGLU →
  down) with :class:`~neuraldraft.core.primitives.GhostBlock` duplicates behind
  it and a ``TextAnnotation`` labelling "×128 experts | 8 active/token".

* **Flow arrows** (:class:`~neuraldraft.core.primitives.FlowArrow`) connect
  every stage; parallel branches fan-out from a single source and fan-in to an
  :class:`OperatorNode`.

* **Bracket** on the bottom labels the layer repeat count ("× 48 layers").

Z-axis coverage model
---------------------
The z-axis (depth toward viewer) uses three context-dependent strategies:

1. **Back-align** — default for single-lane modules (LN, O, down_proj).
   ``z_base = 0``; depth extends toward the viewer as ``d = log₂(in_features)``.
2. **Z-lane offset** — for parallel branches (Q/K/V, gate/up, dual streams).
   Each branch gets ``z_base = lane_index × _Z_LANE``.  Separates concurrent
   data paths visually in depth.
3. **Expert forward** — MoE expert blocks placed at ``z_base = 2 × _Z_LANE``
   (further forward than backbone), with ghost duplicates stacking even further.
"""

from __future__ import annotations

import math
from functools import reduce

from neuraldraft.core.primitives import (
    Bracket,
    Cuboid,
    FlowArrow,
    GhostBlock,
    OperatorNode,
    Scene,
    StyleSpec,
    TextAnnotation,
    Trapezoid,
)
from neuraldraft.styles.base import StyleSheet


# ---------------------------------------------------------------------------
# Layout constants  (3D world units)
# ---------------------------------------------------------------------------

_W        = 1.2    # fixed block width along x (flow direction)
_X_GAP    = 0.65   # gap between stages along x
_Y_GAP    = 0.30   # vertical gap between parallel branches (Q/K/V)
_OP_GAP   = 0.40   # gap around an operator node

# Z-axis coverage constants
_Z_LANE   = 0.35   # z-offset between parallel data-flow lanes
_Z_EXPERT = _Z_LANE * 2   # z-base for expert blocks (forward of backbone)

# log-scale sizing
_MAX_LOG  = 18.0   # log₂ upper bound for normalization (2^18 = 262 K)
_MIN_DIM  = 0.35   # minimum cuboid dimension (h or d)
_MAX_DIM  = 2.5    # maximum cuboid dimension

_EXPERT_Z_STEP = 0.22  # z-offset between ghost expert duplicates


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _prod(shape: list[int]) -> int:
    return reduce(lambda a, b: a * b, shape, 1) if shape else 0


def _total_params(submodule: dict) -> int:
    """Sum of all weight tensor elements in a submodule dict."""
    return sum(_prod(w["shape"]) for w in submodule.get("weights", []))


def _log_dim(features: int) -> float:
    """Map a feature dimension to a 3D cuboid extent via log₂ scale."""
    if features <= 0:
        return _MIN_DIM
    normed = min(math.log2(features + 1) / _MAX_LOG, 1.0)
    return _MIN_DIM + normed * (_MAX_DIM - _MIN_DIM)


def _module_color(name: str, module_type: str, palette: list[str]) -> str:
    n = name.lower()
    t = module_type.lower()
    if t in ("rms_norm", "layer_norm"):
        return palette[3] if len(palette) > 3 else "#d4a5d4"
    if t in ("elementwise_add", "weighted_sum"):
        return "#f0ead6"
    if any(k in n for k in ("q_proj", "k_proj", "v_proj", "o_proj", "attn")):
        return palette[1] if len(palette) > 1 else "#f4a261"
    if t == "moe_expert_ffn" or any(k in n for k in ("mlp", "ffn", "gate", "expert")):
        return palette[2] if len(palette) > 2 else "#a2d2a4"
    return palette[2] if len(palette) > 2 else "#c0c0c0"


def _fmt_params(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}K"
    return str(n)


def _primary_shape(sm: dict) -> tuple[int, int]:
    """Return (out_features, in_features) from the first weight in *sm*.

    For 1-D norms returns (dim, dim).  For empty weights returns (0, 0).
    """
    weights = sm.get("weights", [])
    if not weights:
        return (0, 0)
    shape = weights[0].get("shape", [])
    if len(shape) >= 2:
        return (shape[0], shape[1])
    if len(shape) == 1:
        return (shape[0], shape[0])
    return (0, 0)


def _mk_style(face_color: str, ss: StyleSheet) -> StyleSpec:
    return StyleSpec(
        face_color=face_color,
        edge_color=ss.edge_color,
        edge_width=ss.line_width,
        label_font_size=max(ss.font_size - 1, 8.0),
        label_color=ss.text_color,
    )


def _op_node(
    bid: str,
    symbol: str,
    x: float,
    y: float,
    z: float = 0.0,
    radius: float = 14.0,
) -> OperatorNode:
    return OperatorNode(
        symbol=symbol, x=x, y=y, z=z, radius=radius,
        style=StyleSpec(
            face_color="#ffffff",
            edge_color="#2c3e50",
            edge_width=1.5,
            label_font_size=12.0,
            label_color="#1a1a2e",
        ),
        id=bid,
    )


def _arrow(src: str, dst: str, edge_color: str = "#2c3e50", width: float = 0.9,
           is_skip: bool = False) -> FlowArrow:
    dash = "4 2" if is_skip else None
    color = "#e74c3c" if is_skip else edge_color
    return FlowArrow(
        src_id=src, dst_id=dst, routing="over",
        style=StyleSpec(edge_color=color, edge_width=width, dash_array=dash),
        is_skip=is_skip,
    )


# ---------------------------------------------------------------------------
# Public layout class
# ---------------------------------------------------------------------------

class BlockDesignLayout:
    """Renders the internal dataflow of one transformer block left-to-right.

    Args:
        style: Visual style sheet controlling colors and fonts.
        show_shapes: If True, annotate each block with its weight shape
            (e.g. ``[4096, 2048]``) in small grey text below the param count.
    """

    def __init__(self, style: StyleSheet, *, show_shapes: bool = False) -> None:
        self.style = style
        self.show_shapes = show_shapes

    def _place_op(
        self,
        scene: Scene,
        bid: str,
        symbol: str,
        x: float,
        y: float,
        z: float = 0.0,
        radius: float = 14.0,
        secondary_label: str | None = None,
    ) -> None:
        """Place an OperatorNode and optionally a secondary label below it."""
        scene.add(_op_node(bid, symbol, x, y, z=z, radius=radius))
        if secondary_label:
            scene.add(TextAnnotation(
                text=secondary_label,
                x=x, y=y - 0.28, z=z,
                font_size=7.0, color="#666699", anchor="middle",
            ))

    # ── placement helpers ─────────────────────────────────────────────

    def _place(
        self,
        scene: Scene,
        bid: str,
        label: str,
        sm: dict,
        x: float,
        y_center: float,
        z_base: float = 0.0,
    ) -> tuple[float, float]:
        """Add a Cuboid for *sm* at the given x / y_center / z_base.

        z_base is the **back edge** of the block; depth extends toward the
        viewer (increasing z).  This "back-align" strategy means blocks with
        larger ``in_features`` protrude further forward.

        Returns ``(right_edge_x, y_center)`` of the placed block.
        """
        out_f, in_f = _primary_shape(sm)
        h = _log_dim(out_f)
        d = _log_dim(in_f)
        face_col = _module_color(
            sm.get("name", ""), sm.get("type", ""), self.style.face_palette,
        )
        y0 = y_center - h / 2

        block = Cuboid(
            label=label, x=x, y=y0, z=z_base,
            w=_W, h=h, d=d,
            style=_mk_style(face_col, self.style),
            id=bid,
        )
        scene.add(block)

        # Param count label below the block
        params = _total_params(sm)
        if params > 0:
            scene.add(TextAnnotation(
                text=_fmt_params(params),
                x=x + _W / 2, y=y0 - 0.18, z=z_base + d / 2,
                font_size=8.0, color="#888888", anchor="middle",
            ))

        # Optional weight shape annotation
        if self.show_shapes and sm.get("weights"):
            shape_str = str(sm["weights"][0].get("shape", []))
            y_shape = y0 - 0.18 - (0.14 if params > 0 else 0.0)
            scene.add(TextAnnotation(
                text=shape_str,
                x=x + _W / 2, y=y_shape, z=z_base + d / 2,
                font_size=6.5, color="#aaaaaa", anchor="middle",
            ))

        return (x + _W, y_center)

    # ── main layout ───────────────────────────────────────────────────

    def layout(self, structure: dict) -> Scene:
        """Build a left-to-right dataflow Scene from a structure dict.

        Dispatches to an architecture-specific layout method based on
        ``architecture.block_type``.

        Raises:
            ValueError: If no suitable block entry is found.
        """
        arch = structure.get("architecture", {})
        exec_graph = structure.get("execution_graph", [])
        block_type = arch.get("block_type", "transformer")

        if block_type == "conv":
            return self._layout_conv(arch, exec_graph)
        if block_type == "encoder_decoder":
            return self._layout_encoder_decoder(arch, exec_graph)

        # transformer / moe_transformer — find the *_transformer_block entry
        block_entry = next(
            (e for e in exec_graph if "transformer_block" in e.get("type", "")),
            None,
        )
        if block_entry is None:
            raise ValueError(
                "No 'transformer_block' entry found in execution_graph."
            )
        return self._layout_transformer_block(arch, block_entry)

    # ── transformer / moe_transformer block layout ────────────────────

    def _layout_transformer_block(self, arch: dict, block_entry: dict) -> Scene:
        """Lay out one transformer / MoE-transformer block L→R."""
        submodules     = block_entry.get("submodules", [])
        block_repeat   = block_entry.get("repeat", 1)
        active_per_tok = arch.get("num_experts_per_tok", 0)
        is_moe         = arch.get("is_moe", False)
        num_experts    = arch.get("num_experts", 0) or 0

        by_name: dict[str, dict] = {sm["name"]: sm for sm in submodules}
        ec = self.style.edge_color

        scene = Scene()
        x = 0.0
        Y0 = 0.0

        # Attention half (LN₁ → Q/K/V → ⊗ → O → ⊕ residual → LN₂)
        x, ffn_source = self._layout_attention_half(
            scene, by_name, submodules, x, Y0, ec,
        )

        # FFN half (MoE or Dense)
        if is_moe and num_experts > 1:
            x = self._layout_moe(
                scene, by_name, x, Y0, ffn_source, ec,
                self.style.face_palette, num_experts, active_per_tok,
            )
        else:
            x = self._layout_dense_ffn(
                scene, by_name, submodules, x, Y0, ffn_source, ec,
            )

        # Final residual add
        sm_ln2 = by_name.get("post_attention_layernorm")
        self._place_op(scene, "res_add2", "⊕", x + 0.1, Y0,
                        secondary_label="Residual")
        scene.add(_arrow(self._last_ffn_id, "res_add2", ec))
        scene.add(_arrow("ln2" if sm_ln2 else "res_add1", "res_add2", ec, is_skip=True))
        x += _OP_GAP

        # Layer repeat bracket
        scene.add(Bracket(
            label=f"× {block_repeat} layers",
            x1=0.0,     y1=-0.3, z1=0.0,
            x2=x + 0.2, y2=-0.3, z2=0.0,
            offset=24.0,
            side="right",
            font_size=10.0,
            color=self.style.text_color,
        ))
        return scene

    # ── Attention half (reusable) ─────────────────────────────────────

    def _layout_attention_half(
        self,
        scene: Scene,
        by_name: dict[str, dict],
        submodules: list[dict],
        x: float,
        y0: float,
        ec: str,
    ) -> tuple[float, str]:
        """Lay out LN₁ → Q/K/V → ⊗ → O → ⊕ residual → LN₂.

        Returns ``(next_x, ffn_source_id)`` where *ffn_source_id* is the node
        that the FFN half should connect from.
        """
        # Stage 1: Input LayerNorm
        sm_ln1 = by_name.get("input_layernorm", submodules[0])
        x_right, _ = self._place(scene, "ln1", "LN₁", sm_ln1, x, y0)
        x = x_right + _X_GAP

        # Stage 2: Q / K / V — parallel vertical fan-out with z-lane offsets
        sm_q = by_name.get("self_attn.q_proj")
        sm_k = by_name.get("self_attn.k_proj")
        sm_v = by_name.get("self_attn.v_proj")

        qkv_sms = [("Q", "q_proj", sm_q), ("K", "k_proj", sm_k), ("V", "v_proj", sm_v)]
        qkv_heights = [_log_dim(_primary_shape(sm)[0]) if sm else 0.5 for _, _, sm in qkv_sms]
        total_qkv_h = sum(qkv_heights) + _Y_GAP * 2
        y_top = y0 + total_qkv_h / 2

        y_cur = y_top
        x_qkv = x
        for lane_idx, ((label, bid, sm), h) in enumerate(zip(qkv_sms, qkv_heights)):
            yc = y_cur - h / 2
            if sm is not None:
                self._place(scene, bid, label, sm, x_qkv, yc,
                            z_base=lane_idx * _Z_LANE)
            y_cur -= (h + _Y_GAP)

        for bid in ("q_proj", "k_proj", "v_proj"):
            scene.add(_arrow("ln1", bid, ec))

        x = x_qkv + _W + _X_GAP

        # Stage 3: Attention ⊗ operator
        z_attn = _Z_LANE
        self._place_op(scene, "attn_op", "⊗", x + 0.1, y0,
                        z=z_attn, radius=16.0, secondary_label="Attn")
        for bid in ("q_proj", "k_proj", "v_proj"):
            scene.add(_arrow(bid, "attn_op", ec))
        x += _OP_GAP + _X_GAP

        # Stage 4: O projection
        sm_o = by_name.get("self_attn.o_proj")
        if sm_o:
            x_right, _ = self._place(scene, "o_proj", "O", sm_o, x, y0)
            scene.add(_arrow("attn_op", "o_proj", ec))
            x = x_right + _X_GAP

        # Stage 5: Residual add ⊕
        self._place_op(scene, "res_add1", "⊕", x + 0.1, y0,
                        secondary_label="Residual")
        scene.add(_arrow("o_proj", "res_add1", ec))
        scene.add(_arrow("ln1", "res_add1", ec, is_skip=True))
        x += _OP_GAP + _X_GAP

        # Stage 6: Post-attention LayerNorm
        sm_ln2 = by_name.get("post_attention_layernorm")
        if sm_ln2:
            x_right, _ = self._place(scene, "ln2", "LN₂", sm_ln2, x, y0)
            scene.add(_arrow("res_add1", "ln2", ec))
            x = x_right + _X_GAP

        ffn_source = "ln2" if sm_ln2 else "res_add1"
        return x, ffn_source

    # ── MoE FFN sub-layout ────────────────────────────────────────────

    def _layout_moe(
        self,
        scene: Scene,
        by_name: dict[str, dict],
        x: float,
        y0: float,
        source_id: str,
        ec: str,
        palette: list[str],
        num_experts: int,
        active_per_tok: int,
    ) -> float:
        """Lay out the MoE portion: router → expert FFN → aggregate."""

        # 7a. Router / gate
        sm_gate = by_name.get("mlp.gate")
        if sm_gate:
            x_right, _ = self._place(scene, "router", "Router", sm_gate, x, y0)
            scene.add(_arrow(source_id, "router", ec))
            x = x_right + _X_GAP

        # 7b. Expert FFN: gate_proj & up_proj (parallel) → ⊗ SwiGLU → down_proj
        # Shown as a single representative expert with ghosts behind.
        sm_expert = by_name.get("mlp.experts[k]")
        if sm_expert:
            expert_weights = sm_expert.get("weights", [])
            # Find gate_proj and up_proj and down_proj shapes
            gate_w = next((w for w in expert_weights if "gate" in w["name"]), None)
            up_w   = next((w for w in expert_weights if "up" in w["name"]), None)
            down_w = next((w for w in expert_weights if "down" in w["name"]), None)

            # -- gate_proj & up_proj side by side vertically ----------------
            gate_sm = {"weights": [gate_w]} if gate_w else {"weights": []}
            up_sm   = {"weights": [up_w]}   if up_w   else {"weights": []}

            gate_h = _log_dim(_primary_shape(gate_sm)[0]) if gate_w else 0.5
            up_h   = _log_dim(_primary_shape(up_sm)[0])   if up_w   else 0.5

            y_gate = y0 + (gate_h + _Y_GAP) / 2
            y_up   = y0 - (up_h + _Y_GAP) / 2

            gate_sm["name"] = "expert.gate_proj"
            gate_sm["type"] = "linear"
            up_sm["name"]   = "expert.up_proj"
            up_sm["type"]   = "linear"

            # Expert blocks placed forward in z (z_base = _Z_EXPERT) to
            # separate from backbone; gate/up get different z-lanes within
            # the expert z-range
            self._place(scene, "exp_gate", "gate↑", gate_sm, x, y_gate,
                        z_base=_Z_EXPERT)
            self._place(scene, "exp_up",   "up↑",   up_sm,   x, y_up,
                        z_base=_Z_EXPERT + _Z_LANE)

            scene.add(_arrow("router" if sm_gate else source_id, "exp_gate", ec))
            scene.add(_arrow("router" if sm_gate else source_id, "exp_up",   ec))

            # Ghost duplicates behind expert blocks (further forward in z)
            self._add_expert_ghosts(scene, "exp_gate", x, y_gate, gate_sm, 2,
                                    z_base=_Z_EXPERT)
            self._add_expert_ghosts(scene, "exp_up",   x, y_up,   up_sm,   2,
                                    z_base=_Z_EXPERT + _Z_LANE)

            x += _W + _X_GAP

            # -- SwiGLU multiply ⊗ — z midpoint of gate/up expert z-range ---
            z_swiglu = _Z_EXPERT + _Z_LANE / 2
            self._place_op(scene, "swiglu_op", "⊗", x + 0.1, y0,
                           z=z_swiglu, radius=14.0, secondary_label="SwiGLU")
            scene.add(_arrow("exp_gate", "swiglu_op", ec))
            scene.add(_arrow("exp_up",   "swiglu_op", ec))
            x += _OP_GAP + _X_GAP

            # -- down_proj (forward z like other expert blocks) --------------
            if down_w:
                down_sm = {"weights": [down_w], "name": "expert.down_proj", "type": "linear"}
                self._place(scene, "exp_down", "down↓", down_sm, x, y0,
                            z_base=_Z_EXPERT)
                scene.add(_arrow("swiglu_op", "exp_down", ec))
                self._add_expert_ghosts(scene, "exp_down", x, y0, down_sm, 2,
                                        z_base=_Z_EXPERT)
                x += _W + _X_GAP

            # expert annotation
            note_parts = [f"×{num_experts} experts"]
            if active_per_tok:
                note_parts.append(f"{active_per_tok} active/token")
            scene.add(TextAnnotation(
                text="  |  ".join(note_parts),
                x=x - _X_GAP - _W / 2,
                y=y0 - _log_dim(_primary_shape({"weights": [down_w]} if down_w else {"weights": []})[0]) / 2 - 0.35,
                z=_Z_EXPERT,
                font_size=8.5,
                color="#555577",
                anchor="middle",
            ))

        # 7c. Expert aggregate Σ — back at z=0 (backbone)
        self._place_op(scene, "expert_agg", "Σ", x + 0.1, y0, z=0.0,
                       radius=14.0, secondary_label="Aggregate")
        scene.add(_arrow("exp_down" if sm_expert and down_w else "router", "expert_agg", ec))
        x += _OP_GAP + _X_GAP

        self._last_ffn_id = "expert_agg"
        return x

    # ── Dense FFN sub-layout ──────────────────────────────────────────

    def _layout_dense_ffn(
        self,
        scene: Scene,
        by_name: dict[str, dict],
        submodules: list[dict],
        x: float,
        y0: float,
        source_id: str,
        ec: str,
    ) -> float:
        """Lay out a standard dense FFN: gate + up → ⊗ → down."""
        sm_gate = by_name.get("mlp.gate_proj")
        sm_up   = by_name.get("mlp.up_proj")
        sm_down = by_name.get("mlp.down_proj")

        if sm_gate and sm_up:
            gate_h = _log_dim(_primary_shape(sm_gate)[0])
            up_h   = _log_dim(_primary_shape(sm_up)[0])
            y_gate = y0 + (gate_h + _Y_GAP) / 2
            y_up   = y0 - (up_h + _Y_GAP) / 2

            self._place(scene, "ffn_gate", "gate↑", sm_gate, x, y_gate,
                        z_base=0.0)
            self._place(scene, "ffn_up",   "up↑",   sm_up,   x, y_up,
                        z_base=_Z_LANE)
            scene.add(_arrow(source_id, "ffn_gate", ec))
            scene.add(_arrow(source_id, "ffn_up",   ec))
            x += _W + _X_GAP

            # SwiGLU multiply — z at midpoint of the two lanes
            z_swiglu = _Z_LANE / 2
            self._place_op(scene, "swiglu_op", "⊗", x + 0.1, y0,
                           z=z_swiglu, radius=14.0, secondary_label="SwiGLU")
            scene.add(_arrow("ffn_gate", "swiglu_op", ec))
            scene.add(_arrow("ffn_up",   "swiglu_op", ec))
            x += _OP_GAP + _X_GAP

            if sm_down:
                self._place(scene, "ffn_down", "down↓", sm_down, x, y0)
                scene.add(_arrow("swiglu_op", "ffn_down", ec))
                x += _W + _X_GAP
            self._last_ffn_id = "ffn_down" if sm_down else "swiglu_op"
        else:
            # Fallback: render all remaining MLP submodules linearly
            prev = source_id
            for sm in submodules:
                n = sm.get("name", "")
                if "mlp" not in n or sm.get("type", "") in ("weighted_sum", "elementwise_add"):
                    continue
                bid = n.replace(".", "_")
                self._place(scene, bid, n.split(".")[-1], sm, x, y0)
                scene.add(_arrow(prev, bid, ec))
                prev = bid
                x += _W + _X_GAP
            self._last_ffn_id = prev
        return x

    # ── Conv block layout ─────────────────────────────────────────────

    def _layout_conv(self, arch: dict, exec_graph: list[dict]) -> Scene:
        """Lay out a conv/ResNet block: norm → conv → act → norm → conv → ⊕."""
        block_entry = next(
            (e for e in exec_graph if "conv_block" in e.get("type", "")),
            None,
        )
        if block_entry is None:
            raise ValueError("No 'conv_block' entry found in execution_graph.")

        submodules = block_entry.get("submodules", [])
        block_repeat = block_entry.get("repeat", 1)

        by_name = {sm["name"]: sm for sm in submodules}
        ec = self.style.edge_color
        scene = Scene()
        x = 0.0
        Y0 = 0.0
        prev = None

        for sm in submodules:
            name = sm.get("name", "")
            stype = sm.get("type", "")
            bid = name.replace(".", "_").replace(" ", "_")

            if stype in ("elementwise_add", "weighted_sum"):
                scene.add(_op_node(bid, "⊕", x + 0.1, Y0))
                if prev:
                    scene.add(_arrow(prev, bid, ec))
                # Skip connection from first submodule
                first_bid = submodules[0]["name"].replace(".", "_").replace(" ", "_")
                if first_bid != bid:
                    scene.add(_arrow(first_bid, bid, ec, is_skip=True))
                prev = bid
                x += _OP_GAP + _X_GAP
            elif stype in ("silu", "relu", "gelu"):
                # Activation: render as an operator node with function name
                scene.add(_op_node(bid, stype[:4], x + 0.1, Y0, radius=12.0))
                if prev:
                    scene.add(_arrow(prev, bid, ec))
                prev = bid
                x += _OP_GAP + _X_GAP
            else:
                short_label = name.split(".")[-1] if "." in name else name
                x_right, _ = self._place(scene, bid, short_label, sm, x, Y0)
                if prev:
                    scene.add(_arrow(prev, bid, ec))
                prev = bid
                x = x_right + _X_GAP

        scene.add(Bracket(
            label=f"× {block_repeat} blocks",
            x1=0.0,     y1=-0.3, z1=0.0,
            x2=x + 0.2, y2=-0.3, z2=0.0,
            offset=24.0,
            side="right",
            font_size=10.0,
            color=self.style.text_color,
        ))
        return scene

    # ── Encoder-decoder layout ────────────────────────────────────────

    def _layout_encoder_decoder(self, arch: dict, exec_graph: list[dict]) -> Scene:
        """Lay out an encoder-decoder block with cross-attention.

        Renders the **decoder block** (which contains self-attn + cross-attn +
        FFN) since it is the most complex representative block.
        """
        dec_entry = next(
            (e for e in exec_graph if "cross_attn" in e.get("type", "")),
            None,
        )
        if dec_entry is None:
            # Fall back to any transformer_block
            dec_entry = next(
                (e for e in exec_graph if "transformer_block" in e.get("type", "")),
                None,
            )
        if dec_entry is None:
            raise ValueError("No decoder block found in execution_graph.")

        submodules = dec_entry.get("submodules", [])
        block_repeat = dec_entry.get("repeat", 1)
        by_name = {sm["name"]: sm for sm in submodules}
        ec = self.style.edge_color

        scene = Scene()
        x = 0.0
        Y0 = 0.0

        # Self-attention half (reuses the standard attention layout)
        x, cross_source = self._layout_attention_half(
            scene, by_name, submodules, x, Y0, ec,
        )

        # Cross-attention half
        x = self._layout_cross_attention_half(
            scene, by_name, x, Y0, cross_source, ec,
        )

        # FFN
        x = self._layout_dense_ffn(
            scene, by_name, submodules, x, Y0, self._cross_out_id, ec,
        )

        # Final residual add
        scene.add(_op_node("res_add_final", "⊕", x + 0.1, Y0))
        scene.add(_arrow(self._last_ffn_id, "res_add_final", ec))
        scene.add(_arrow(self._cross_out_id, "res_add_final", ec, is_skip=True))
        x += _OP_GAP

        label_parts = [f"× {block_repeat} layers"]
        enc_layers = arch.get("num_encoder_layers")
        if enc_layers:
            label_parts.append(f"(+{enc_layers} encoder)")
        scene.add(Bracket(
            label=" ".join(label_parts),
            x1=0.0,     y1=-0.3, z1=0.0,
            x2=x + 0.2, y2=-0.3, z2=0.0,
            offset=24.0,
            side="right",
            font_size=10.0,
            color=self.style.text_color,
        ))
        return scene

    # ── Cross-attention half ──────────────────────────────────────────

    def _layout_cross_attention_half(
        self,
        scene: Scene,
        by_name: dict[str, dict],
        x: float,
        y0: float,
        source_id: str,
        ec: str,
    ) -> float:
        """Lay out cross-attention: LN → Q (from decoder) + K/V (from encoder) → ⊗ → O → ⊕.

        Sets ``self._cross_out_id`` to the last node ID in this half.
        Returns the next x cursor position.
        """
        # Cross-attention LayerNorm
        sm_xln = by_name.get("cross_attn_layer_norm")
        if sm_xln:
            x_right, _ = self._place(scene, "x_ln", "LN_x", sm_xln, x, y0)
            scene.add(_arrow(source_id, "x_ln", ec))
            x = x_right + _X_GAP
            q_source = "x_ln"
        else:
            q_source = source_id

        # Cross-attention Q/K/V
        sm_xq = by_name.get("cross_attn.q_proj")
        sm_xk = by_name.get("cross_attn.k_proj")
        sm_xv = by_name.get("cross_attn.v_proj")

        xqkv = [("Qx", "xq_proj", sm_xq), ("Kx", "xk_proj", sm_xk), ("Vx", "xv_proj", sm_xv)]
        xqkv_heights = [_log_dim(_primary_shape(sm)[0]) if sm else 0.5 for _, _, sm in xqkv]
        total_h = sum(xqkv_heights) + _Y_GAP * 2
        y_top = y0 + total_h / 2

        y_cur = y_top
        x_qkv = x
        for lane_idx, ((label, bid, sm), h) in enumerate(zip(xqkv, xqkv_heights)):
            yc = y_cur - h / 2
            if sm is not None:
                self._place(scene, bid, label, sm, x_qkv, yc,
                            z_base=lane_idx * _Z_LANE)
            y_cur -= (h + _Y_GAP)

        # Q comes from decoder, K/V conceptually from encoder
        scene.add(_arrow(q_source, "xq_proj", ec))
        scene.add(_arrow(q_source, "xk_proj", ec))
        scene.add(_arrow(q_source, "xv_proj", ec))

        # Encoder source annotation for K/V
        scene.add(TextAnnotation(
            text="← encoder", x=x_qkv - 0.15,
            y=y0 - total_h / 2 - 0.25, z=0.0,
            font_size=7.5, color="#888888", anchor="end",
        ))

        x = x_qkv + _W + _X_GAP

        # Cross-attention ⊗
        self._place_op(scene, "x_attn_op", "⊗", x + 0.1, y0,
                       z=_Z_LANE, radius=16.0, secondary_label="Cross-Attn")
        for bid in ("xq_proj", "xk_proj", "xv_proj"):
            scene.add(_arrow(bid, "x_attn_op", ec))
        x += _OP_GAP + _X_GAP

        # Cross-attention O projection
        sm_xo = by_name.get("cross_attn.o_proj")
        if sm_xo:
            x_right, _ = self._place(scene, "xo_proj", "Ox", sm_xo, x, y0)
            scene.add(_arrow("x_attn_op", "xo_proj", ec))
            x = x_right + _X_GAP

        # Residual add for cross-attention
        scene.add(_op_node("res_add_cross", "⊕", x + 0.1, y0))
        last_cross = "xo_proj" if sm_xo else "x_attn_op"
        scene.add(_arrow(last_cross, "res_add_cross", ec))
        scene.add(_arrow(q_source, "res_add_cross", ec, is_skip=True))
        x += _OP_GAP + _X_GAP

        # Post cross-attention LN
        sm_post_xln = by_name.get("post_attention_layernorm")
        if sm_post_xln:
            x_right, _ = self._place(scene, "post_x_ln", "LN_px", sm_post_xln, x, y0)
            scene.add(_arrow("res_add_cross", "post_x_ln", ec))
            x = x_right + _X_GAP
            self._cross_out_id = "post_x_ln"
        else:
            self._cross_out_id = "res_add_cross"

        return x

    # ── Expert ghost duplicates ───────────────────────────────────────

    def _add_expert_ghosts(
        self,
        scene: Scene,
        base_id: str,
        x: float,
        y_center: float,
        sm: dict,
        count: int = 2,
        z_base: float = 0.0,
    ) -> None:
        out_f, in_f = _primary_shape(sm)
        h = _log_dim(out_f)
        d = _log_dim(in_f)
        y0 = y_center - h / 2

        ghost_style = StyleSpec(
            face_color=_module_color(sm.get("name", ""), sm.get("type", ""), self.style.face_palette),
            edge_color=self.style.edge_color,
            edge_width=self.style.line_width * 0.5,
            opacity=0.22,
            dash_array="3 2",
        )
        for i in range(1, count + 1):
            scene.add(GhostBlock(
                label="",
                x=x, y=y0, z=z_base + d + i * _EXPERT_Z_STEP,
                w=_W, h=h, d=d,
                ghost_style="wireframe",
                style=ghost_style,
                id=f"{base_id}_ghost_{i}",
            ))
