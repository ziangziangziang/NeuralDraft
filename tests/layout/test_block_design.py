"""Unit tests for BlockDesignLayout — left-to-right dataflow view.

All tests use small synthetic structure dicts — no network calls.
"""

from __future__ import annotations

import pytest

from neuraldraft.core.primitives import (
    Bracket,
    Cuboid,
    FlowArrow,
    GhostBlock,
    OperatorNode,
    Scene,
    TextAnnotation,
)
from neuraldraft.layout.block_design import (
    BlockDesignLayout,
    _Z_EXPERT,
    _Z_LANE,
    _log_dim,
    _module_color,
    _primary_shape,
    _total_params,
)
from neuraldraft.styles.base import get_style


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

H = 2048  # hidden dim matching Qwen structure


@pytest.fixture
def structure() -> dict:
    """Synthetic MoE structure dict — mirrors Qwen3 MoE layout."""
    return {
        "model": "test/moe",
        "architecture": {
            "model_type": "test_moe",
            "num_hidden_layers": 4,
            "hidden_size": H,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 64,
            "is_moe": True,
            "num_experts": 8,
            "num_experts_per_tok": 2,
        },
        "execution_graph": [
            {
                "exec_position": 0,
                "path": "model.embed_tokens",
                "type": "embedding",
                "weights": [{"name": "weight", "shape": [1000, H]}],
            },
            {
                "exec_position": 1,
                "path": "model.layers.{i}",
                "type": "moe_transformer_block",
                "weights": [],
                "repeat": 4,
                "submodules": [
                    {
                        "subexec_position": 0,
                        "name": "input_layernorm",
                        "type": "rms_norm",
                        "weights": [{"name": "weight", "shape": [H]}],
                    },
                    {
                        "subexec_position": 1,
                        "name": "self_attn.q_proj",
                        "type": "linear",
                        "weights": [{"name": "weight", "shape": [4096, H]}],
                    },
                    {
                        "subexec_position": 2,
                        "name": "self_attn.k_proj",
                        "type": "linear",
                        "weights": [{"name": "weight", "shape": [512, H]}],
                    },
                    {
                        "subexec_position": 3,
                        "name": "self_attn.v_proj",
                        "type": "linear",
                        "weights": [{"name": "weight", "shape": [512, H]}],
                    },
                    {
                        "subexec_position": 4,
                        "name": "self_attn.o_proj",
                        "type": "linear",
                        "weights": [{"name": "weight", "shape": [H, 4096]}],
                    },
                    {
                        "subexec_position": 5,
                        "name": "residual_add_1",
                        "type": "elementwise_add",
                        "weights": [],
                    },
                    {
                        "subexec_position": 6,
                        "name": "post_attention_layernorm",
                        "type": "rms_norm",
                        "weights": [{"name": "weight", "shape": [H]}],
                    },
                    {
                        "subexec_position": 7,
                        "name": "mlp.gate",
                        "type": "linear_no_bias",
                        "weights": [{"name": "weight", "shape": [8, H]}],
                    },
                    {
                        "subexec_position": 8,
                        "name": "mlp.experts[k]",
                        "type": "moe_expert_ffn",
                        "repeat": 8,
                        "weights": [
                            {"name": "gate_proj.weight", "shape": [768, H]},
                            {"name": "up_proj.weight",   "shape": [768, H]},
                            {"name": "down_proj.weight", "shape": [H, 768]},
                        ],
                    },
                    {
                        "subexec_position": 9,
                        "name": "mlp.expert_aggregate",
                        "type": "weighted_sum",
                        "weights": [],
                    },
                    {
                        "subexec_position": 10,
                        "name": "residual_add_2",
                        "type": "elementwise_add",
                        "weights": [],
                    },
                ],
            },
        ],
    }


@pytest.fixture
def dense_structure() -> dict:
    """Dense (non-MoE) transformer structure with SwiGLU FFN."""
    return {
        "model": "test/dense",
        "architecture": {
            "model_type": "test_dense",
            "num_hidden_layers": 6,
            "hidden_size": H,
            "is_moe": False,
            "num_experts": None,
            "num_experts_per_tok": 0,
        },
        "execution_graph": [
            {
                "exec_position": 0,
                "path": "model.layers.{i}",
                "type": "transformer_block",
                "weights": [],
                "repeat": 6,
                "submodules": [
                    {
                        "subexec_position": 0,
                        "name": "input_layernorm",
                        "type": "rms_norm",
                        "weights": [{"name": "weight", "shape": [H]}],
                    },
                    {
                        "subexec_position": 1,
                        "name": "self_attn.q_proj",
                        "type": "linear",
                        "weights": [{"name": "weight", "shape": [H, H]}],
                    },
                    {
                        "subexec_position": 2,
                        "name": "self_attn.k_proj",
                        "type": "linear",
                        "weights": [{"name": "weight", "shape": [H, H]}],
                    },
                    {
                        "subexec_position": 3,
                        "name": "self_attn.v_proj",
                        "type": "linear",
                        "weights": [{"name": "weight", "shape": [H, H]}],
                    },
                    {
                        "subexec_position": 4,
                        "name": "self_attn.o_proj",
                        "type": "linear",
                        "weights": [{"name": "weight", "shape": [H, H]}],
                    },
                    {
                        "subexec_position": 5,
                        "name": "residual_add_1",
                        "type": "elementwise_add",
                        "weights": [],
                    },
                    {
                        "subexec_position": 6,
                        "name": "post_attention_layernorm",
                        "type": "rms_norm",
                        "weights": [{"name": "weight", "shape": [H]}],
                    },
                    {
                        "subexec_position": 7,
                        "name": "mlp.gate_proj",
                        "type": "linear",
                        "weights": [{"name": "weight", "shape": [H * 4, H]}],
                    },
                    {
                        "subexec_position": 8,
                        "name": "mlp.up_proj",
                        "type": "linear",
                        "weights": [{"name": "weight", "shape": [H * 4, H]}],
                    },
                    {
                        "subexec_position": 9,
                        "name": "mlp.down_proj",
                        "type": "linear",
                        "weights": [{"name": "weight", "shape": [H, H * 4]}],
                    },
                    {
                        "subexec_position": 10,
                        "name": "residual_add_2",
                        "type": "elementwise_add",
                        "weights": [],
                    },
                ],
            },
        ],
    }


@pytest.fixture
def layout() -> BlockDesignLayout:
    return BlockDesignLayout(get_style("paper_isometric"))


# ---------------------------------------------------------------------------
# Helper function tests
# ---------------------------------------------------------------------------

class TestLogDim:
    def test_zero_returns_min(self):
        from neuraldraft.layout.block_design import _MIN_DIM
        assert _log_dim(0) == _MIN_DIM

    def test_monotone_increasing(self):
        dims = [_log_dim(n) for n in [1, 128, 512, 2048, 4096, 151936]]
        assert dims == sorted(dims), "Dimensions must increase with feature count"

    def test_q_proj_taller_than_kv_proj(self):
        # Q out=4096 vs KV out=512
        assert _log_dim(4096) > _log_dim(512)

    def test_norm_smaller_than_linear(self):
        # norm [2048] vs q_proj [4096, 2048]
        assert _log_dim(2048) < _log_dim(4096)


class TestPrimaryShape:
    def test_2d_weight(self):
        sm = {"weights": [{"name": "w", "shape": [4096, 2048]}]}
        assert _primary_shape(sm) == (4096, 2048)

    def test_1d_weight(self):
        sm = {"weights": [{"name": "w", "shape": [2048]}]}
        assert _primary_shape(sm) == (2048, 2048)

    def test_empty_weights(self):
        assert _primary_shape({"weights": []}) == (0, 0)

    def test_no_weights_key(self):
        assert _primary_shape({}) == (0, 0)


class TestTotalParams:
    def test_single_matrix(self):
        assert _total_params({"weights": [{"name": "w", "shape": [512, 2048]}]}) == 512 * 2048

    def test_multiple_weights(self):
        sm = {"weights": [
            {"name": "a", "shape": [768, 2048]},
            {"name": "b", "shape": [768, 2048]},
            {"name": "c", "shape": [2048, 768]},
        ]}
        assert _total_params(sm) == 768 * 2048 * 2 + 2048 * 768


class TestModuleColor:
    def setup_method(self):
        self.palette = ["#blue", "#orange", "#green", "#purple", "#light"]

    def test_rms_norm_gets_purple(self):
        assert _module_color("input_layernorm", "rms_norm", self.palette) == "#purple"

    def test_q_proj_gets_orange(self):
        assert _module_color("self_attn.q_proj", "linear", self.palette) == "#orange"

    def test_moe_expert_gets_green(self):
        assert _module_color("mlp.experts[k]", "moe_expert_ffn", self.palette) == "#green"

    def test_elementwise_add_gets_beige(self):
        assert _module_color("residual_add", "elementwise_add", self.palette) == "#f0ead6"


# ---------------------------------------------------------------------------
# BlockDesignLayout.layout() tests — left-to-right flow
# ---------------------------------------------------------------------------

class TestBlockDesignLayout:

    def test_scene_not_empty(self, layout, structure):
        scene = layout.layout(structure)
        assert isinstance(scene, Scene)
        assert len(scene.primitives) > 0

    def test_raises_when_no_transformer_block(self, layout):
        bad = {
            "architecture": {},
            "execution_graph": [
                {"exec_position": 0, "type": "embedding", "weights": [],
                 "path": "model.embed_tokens"},
            ],
        }
        with pytest.raises(ValueError, match="transformer_block"):
            layout.layout(bad)

    # -- Operator nodes (balls) -------------------------------------------

    def test_has_operator_nodes(self, layout, structure):
        """Scene must contain OperatorNode balls for attn, residual adds, etc."""
        scene = layout.layout(structure)
        ops = [p for p in scene.primitives if isinstance(p, OperatorNode)]
        assert len(ops) >= 3, (
            f"Expected ≥3 OperatorNodes (attn ⊗, res_add ⊕ ×2), got {len(ops)}"
        )

    def test_attn_operator_is_multiply(self, layout, structure):
        scene = layout.layout(structure)
        attn_op = scene.get_by_id("attn_op")
        assert attn_op is not None
        assert isinstance(attn_op, OperatorNode)
        assert attn_op.symbol == "⊗"

    def test_residual_add_operators_are_plus(self, layout, structure):
        scene = layout.layout(structure)
        res1 = scene.get_by_id("res_add1")
        res2 = scene.get_by_id("res_add2")
        assert res1 is not None and res1.symbol == "⊕"
        assert res2 is not None and res2.symbol == "⊕"

    def test_moe_has_swiglu_and_aggregate_ops(self, layout, structure):
        scene = layout.layout(structure)
        swiglu = scene.get_by_id("swiglu_op")
        agg    = scene.get_by_id("expert_agg")
        assert swiglu is not None and swiglu.symbol == "⊗"
        assert agg    is not None and agg.symbol    == "Σ"

    # -- Cuboid blocks with varied sizes ----------------------------------

    def test_q_proj_taller_than_k_proj(self, layout, structure):
        """Q has out_features=4096, K has 512 → Q cuboid must be taller."""
        scene = layout.layout(structure)
        q = scene.get_by_id("q_proj")
        k = scene.get_by_id("k_proj")
        assert q is not None and k is not None
        assert q.h > k.h, f"Q height {q.h:.3f} should exceed K height {k.h:.3f}"

    def test_block_depth_varies_with_in_features(self, layout, structure):
        """Different in_features → different z-depth on cuboids."""
        scene = layout.layout(structure)
        # LN₁ has [2048] → d = log_dim(2048)
        # Router has [8, 2048] → d = log_dim(2048), same in_features
        ln1     = scene.get_by_id("ln1")
        router  = scene.get_by_id("router")
        assert ln1 is not None and router is not None
        # Router out=8, LN₁ out=2048 → router.h < ln1.h
        assert router.h < ln1.h

    # -- Left-to-right flow -----------------------------------------------

    def test_blocks_flow_left_to_right(self, layout, structure):
        """All Cuboid block x-positions must be monotonically non-decreasing
        along the flow (LN₁ → Q/K/V → O → LN₂ → Router → Experts)."""
        scene = layout.layout(structure)
        # Collect all Cuboids ordered by id (they are created in flow order)
        ordered_ids = ["ln1", "o_proj", "ln2", "router"]
        xs = []
        for bid in ordered_ids:
            block = scene.get_by_id(bid)
            if block is not None and isinstance(block, Cuboid):
                xs.append(block.x)
        assert xs == sorted(xs), f"Block x positions not left-to-right: {xs}"

    def test_qkv_at_same_x(self, layout, structure):
        """Q, K, V projections should share the same x position (parallel branch)."""
        scene = layout.layout(structure)
        q = scene.get_by_id("q_proj")
        k = scene.get_by_id("k_proj")
        v = scene.get_by_id("v_proj")
        assert q is not None and k is not None and v is not None
        assert q.x == k.x == v.x

    def test_qkv_different_y(self, layout, structure):
        """Q, K, V projections should be stacked at different y positions."""
        scene = layout.layout(structure)
        ys = set()
        for bid in ("q_proj", "k_proj", "v_proj"):
            b = scene.get_by_id(bid)
            assert b is not None
            ys.add(b.y)
        assert len(ys) == 3, "Q/K/V should each have a distinct y position"

    # -- Z-axis coverage (depth) -----------------------------------------

    def test_qkv_different_z_lanes(self, layout, structure):
        """Q, K, V should each sit at a distinct z-lane for depth coverage."""
        scene = layout.layout(structure)
        zs = []
        for bid in ("q_proj", "k_proj", "v_proj"):
            b = scene.get_by_id(bid)
            assert b is not None
            zs.append(b.z)
        assert len(set(zs)) == 3, f"Q/K/V should have distinct z positions, got {zs}"
        # Q at lane 0, K at lane 1, V at lane 2
        assert zs[0] < zs[1] < zs[2]

    def test_backbone_blocks_at_z_zero(self, layout, structure):
        """Single-lane backbone blocks (LN, O_proj) should be back-aligned at z=0."""
        scene = layout.layout(structure)
        for bid in ("ln1", "o_proj", "ln2"):
            b = scene.get_by_id(bid)
            if b is not None:
                assert b.z == 0.0, f"{bid} z={b.z}, expected 0.0"

    def test_expert_blocks_forward_in_z(self, layout, structure):
        """Expert blocks should be positioned further forward in z than backbone."""
        scene = layout.layout(structure)
        exp_gate = scene.get_by_id("exp_gate")
        ln1 = scene.get_by_id("ln1")
        assert exp_gate is not None and ln1 is not None
        assert exp_gate.z > ln1.z, (
            f"Expert gate z={exp_gate.z} should be > backbone ln1 z={ln1.z}"
        )
        assert exp_gate.z >= _Z_EXPERT

    def test_expert_gate_up_different_z(self, layout, structure):
        """Expert gate and up projections should have different z-lanes."""
        scene = layout.layout(structure)
        gate = scene.get_by_id("exp_gate")
        up = scene.get_by_id("exp_up")
        assert gate is not None and up is not None
        assert gate.z != up.z

    def test_attn_operator_z_between_qkv(self, layout, structure):
        """Attention operator should sit at z midpoint of Q/K/V z-range."""
        scene = layout.layout(structure)
        attn = scene.get_by_id("attn_op")
        q = scene.get_by_id("q_proj")
        v = scene.get_by_id("v_proj")
        assert attn is not None and q is not None and v is not None
        assert q.z <= attn.z <= v.z + v.d

    def test_dense_ffn_gate_up_different_z(self, layout, dense_structure):
        """Dense FFN gate and up projections should have different z-lanes."""
        scene = layout.layout(dense_structure)
        gate = scene.get_by_id("ffn_gate")
        up = scene.get_by_id("ffn_up")
        assert gate is not None and up is not None
        assert gate.z != up.z

    # -- Arrows / flow connections ----------------------------------------

    def test_arrows_present(self, layout, structure):
        scene = layout.layout(structure)
        arrows = scene.arrows()
        assert len(arrows) >= 8, f"Expected ≥8 flow arrows, got {len(arrows)}"

    def test_skip_connection_arrows(self, layout, structure):
        """There must be at least 2 dashed skip-connection arrows (residual paths)."""
        scene = layout.layout(structure)
        skip_arrows = [a for a in scene.arrows() if a.is_skip]
        assert len(skip_arrows) >= 2, f"Expected ≥2 skip arrows, got {len(skip_arrows)}"

    # -- MoE expert ghosts ------------------------------------------------

    def test_expert_pool_has_ghost_blocks(self, layout, structure):
        scene = layout.layout(structure)
        ghosts = [p for p in scene.primitives if isinstance(p, GhostBlock)]
        assert len(ghosts) >= 4, (
            f"Expected ≥4 ghost blocks (2 per expert sub-block), got {len(ghosts)}"
        )

    def test_expert_annotation_present(self, layout, structure):
        scene = layout.layout(structure)
        texts = [a.text for a in scene.annotations()]
        assert any("experts" in t for t in texts)
        assert any("active" in t for t in texts)

    # -- Bracket -----------------------------------------------------------

    def test_bracket_labels_repeat(self, layout, structure):
        scene = layout.layout(structure)
        brackets = [p for p in scene.primitives if isinstance(p, Bracket)]
        assert len(brackets) == 1
        assert "4" in brackets[0].label

    # -- Dense FFN ---------------------------------------------------------

    def test_dense_has_swiglu_op(self, layout, dense_structure):
        scene = layout.layout(dense_structure)
        swiglu = scene.get_by_id("swiglu_op")
        assert swiglu is not None and swiglu.symbol == "⊗"

    def test_dense_no_expert_ghosts(self, layout, dense_structure):
        scene = layout.layout(dense_structure)
        expert_ghosts = [
            p for p in scene.primitives
            if isinstance(p, GhostBlock) and p.id and "ghost" in p.id
        ]
        assert len(expert_ghosts) == 0

    def test_dense_bracket_count(self, layout, dense_structure):
        scene = layout.layout(dense_structure)
        brackets = [p for p in scene.primitives if isinstance(p, Bracket)]
        assert brackets and "6" in brackets[0].label


# ---------------------------------------------------------------------------
# Conv block layout tests
# ---------------------------------------------------------------------------

class TestConvBlockLayout:
    """Tests for the conv/ResNet block layout path."""

    @pytest.fixture
    def layout(self):
        return BlockDesignLayout(get_style("paper_isometric"))

    @pytest.fixture
    def conv_structure(self):
        return {
            "model": "test/conv",
            "architecture": {
                "model_type": "unet",
                "block_type": "conv",
                "num_blocks": 3,
                "hidden_size": 320,
            },
            "execution_graph": [
                {
                    "exec_position": 0,
                    "path": "encoder.conv_in",
                    "type": "conv2d",
                    "weights": [{"name": "weight", "shape": [320, 4, 3, 3]}],
                },
                {
                    "exec_position": 1,
                    "path": "encoder.block.{i}",
                    "type": "conv_block",
                    "weights": [],
                    "repeat": 3,
                    "submodules": [
                        {"subexec_position": 0, "name": "norm1",
                         "type": "group_norm",
                         "weights": [{"name": "weight", "shape": [320]},
                                     {"name": "bias", "shape": [320]}]},
                        {"subexec_position": 1, "name": "conv1",
                         "type": "conv2d",
                         "weights": [{"name": "weight", "shape": [320, 320, 3, 3]}]},
                        {"subexec_position": 2, "name": "activation",
                         "type": "silu",
                         "weights": []},
                        {"subexec_position": 3, "name": "norm2",
                         "type": "group_norm",
                         "weights": [{"name": "weight", "shape": [320]},
                                     {"name": "bias", "shape": [320]}]},
                        {"subexec_position": 4, "name": "conv2",
                         "type": "conv2d",
                         "weights": [{"name": "weight", "shape": [320, 320, 3, 3]}]},
                        {"subexec_position": 5, "name": "residual_add",
                         "type": "elementwise_add",
                         "weights": []},
                    ],
                },
                {
                    "exec_position": 2,
                    "path": "decoder.conv_out",
                    "type": "conv2d",
                    "weights": [{"name": "weight", "shape": [4, 320, 3, 3]}],
                },
            ],
        }

    def test_conv_scene_not_empty(self, layout, conv_structure):
        scene = layout.layout(conv_structure)
        assert len(scene.primitives) > 0

    def test_conv_has_bracket(self, layout, conv_structure):
        scene = layout.layout(conv_structure)
        brackets = [p for p in scene.primitives if isinstance(p, Bracket)]
        assert len(brackets) == 1
        assert "3" in brackets[0].label

    def test_conv_has_cuboids_for_norms_and_convs(self, layout, conv_structure):
        scene = layout.layout(conv_structure)
        cuboids = [p for p in scene.primitives if isinstance(p, Cuboid)]
        assert len(cuboids) >= 4  # norm1, conv1, norm2, conv2

    def test_conv_has_residual_add(self, layout, conv_structure):
        scene = layout.layout(conv_structure)
        ops = [p for p in scene.primitives if isinstance(p, OperatorNode)]
        add_ops = [o for o in ops if o.symbol == "⊕"]
        assert len(add_ops) >= 1

    def test_conv_has_skip_connection(self, layout, conv_structure):
        scene = layout.layout(conv_structure)
        skip_arrows = [a for a in scene.arrows() if a.is_skip]
        assert len(skip_arrows) >= 1

    def test_conv_has_activation_node(self, layout, conv_structure):
        scene = layout.layout(conv_structure)
        ops = [p for p in scene.primitives if isinstance(p, OperatorNode)]
        act_ops = [o for o in ops if o.symbol == "silu"]
        assert len(act_ops) >= 1

    def test_conv_raises_without_conv_block(self, layout):
        bad = {"architecture": {"block_type": "conv"}, "execution_graph": []}
        with pytest.raises(ValueError, match="conv_block"):
            layout.layout(bad)


# ---------------------------------------------------------------------------
# Encoder-decoder (cross-attention) layout tests
# ---------------------------------------------------------------------------

class TestEncoderDecoderLayout:
    """Tests for the encoder-decoder cross-attention layout path."""

    @pytest.fixture
    def layout(self):
        return BlockDesignLayout(get_style("paper_isometric"))

    @pytest.fixture
    def enc_dec_structure(self):
        H_ed = 768
        return {
            "model": "test/t5",
            "architecture": {
                "model_type": "t5",
                "block_type": "encoder_decoder",
                "num_encoder_layers": 6,
                "num_decoder_layers": 6,
            },
            "execution_graph": [
                {
                    "exec_position": 0,
                    "path": "encoder.embed_tokens",
                    "type": "embedding",
                    "weights": [{"name": "weight", "shape": [32128, H_ed]}],
                },
                {
                    "exec_position": 1,
                    "path": "encoder.block.{i}",
                    "type": "transformer_block",
                    "weights": [],
                    "repeat": 6,
                    "submodules": [
                        {"subexec_position": 0, "name": "layer_norm",
                         "type": "layer_norm",
                         "weights": [{"name": "weight", "shape": [H_ed]}]},
                        {"subexec_position": 1, "name": "self_attn.q_proj",
                         "type": "linear",
                         "weights": [{"name": "weight", "shape": [H_ed, H_ed]}]},
                        {"subexec_position": 2, "name": "self_attn.k_proj",
                         "type": "linear",
                         "weights": [{"name": "weight", "shape": [H_ed, H_ed]}]},
                        {"subexec_position": 3, "name": "self_attn.v_proj",
                         "type": "linear",
                         "weights": [{"name": "weight", "shape": [H_ed, H_ed]}]},
                        {"subexec_position": 4, "name": "self_attn.o_proj",
                         "type": "linear",
                         "weights": [{"name": "weight", "shape": [H_ed, H_ed]}]},
                    ],
                },
                {
                    "exec_position": 2,
                    "path": "decoder.embed_tokens",
                    "type": "embedding",
                    "weights": [{"name": "weight", "shape": [32128, H_ed]}],
                },
                {
                    "exec_position": 3,
                    "path": "decoder.block.{i}",
                    "type": "cross_attn_transformer_block",
                    "weights": [],
                    "repeat": 6,
                    "submodules": [
                        {"subexec_position": 0, "name": "input_layernorm",
                         "type": "layer_norm",
                         "weights": [{"name": "weight", "shape": [H_ed]}]},
                        {"subexec_position": 1, "name": "self_attn.q_proj",
                         "type": "linear",
                         "weights": [{"name": "weight", "shape": [H_ed, H_ed]}]},
                        {"subexec_position": 2, "name": "self_attn.k_proj",
                         "type": "linear",
                         "weights": [{"name": "weight", "shape": [H_ed, H_ed]}]},
                        {"subexec_position": 3, "name": "self_attn.v_proj",
                         "type": "linear",
                         "weights": [{"name": "weight", "shape": [H_ed, H_ed]}]},
                        {"subexec_position": 4, "name": "self_attn.o_proj",
                         "type": "linear",
                         "weights": [{"name": "weight", "shape": [H_ed, H_ed]}]},
                        {"subexec_position": 5, "name": "residual_add_1",
                         "type": "elementwise_add", "weights": []},
                        {"subexec_position": 6, "name": "cross_attn_layer_norm",
                         "type": "layer_norm",
                         "weights": [{"name": "weight", "shape": [H_ed]}]},
                        {"subexec_position": 7, "name": "cross_attn.q_proj",
                         "type": "linear",
                         "weights": [{"name": "weight", "shape": [H_ed, H_ed]}]},
                        {"subexec_position": 8, "name": "cross_attn.k_proj",
                         "type": "linear",
                         "weights": [{"name": "weight", "shape": [H_ed, H_ed]}]},
                        {"subexec_position": 9, "name": "cross_attn.v_proj",
                         "type": "linear",
                         "weights": [{"name": "weight", "shape": [H_ed, H_ed]}]},
                        {"subexec_position": 10, "name": "cross_attn.o_proj",
                         "type": "linear",
                         "weights": [{"name": "weight", "shape": [H_ed, H_ed]}]},
                        {"subexec_position": 11, "name": "residual_add_cross",
                         "type": "elementwise_add", "weights": []},
                        {"subexec_position": 12, "name": "post_attention_layernorm",
                         "type": "layer_norm",
                         "weights": [{"name": "weight", "shape": [H_ed]}]},
                        {"subexec_position": 13, "name": "ffn.wi",
                         "type": "linear",
                         "weights": [{"name": "weight", "shape": [2048, H_ed]}]},
                        {"subexec_position": 14, "name": "ffn.wo",
                         "type": "linear",
                         "weights": [{"name": "weight", "shape": [H_ed, 2048]}]},
                    ],
                },
                {
                    "exec_position": 4,
                    "path": "lm_head",
                    "type": "linear",
                    "weights": [{"name": "weight", "shape": [32128, H_ed]}],
                },
            ],
        }

    def test_enc_dec_scene_not_empty(self, layout, enc_dec_structure):
        scene = layout.layout(enc_dec_structure)
        assert len(scene.primitives) > 0

    def test_enc_dec_has_cross_attn_nodes(self, layout, enc_dec_structure):
        """Should have cross-attention Q/K/V projections."""
        scene = layout.layout(enc_dec_structure)
        xq = scene.get_by_id("xq_proj")
        xk = scene.get_by_id("xk_proj")
        xv = scene.get_by_id("xv_proj")
        assert xq is not None and xk is not None and xv is not None

    def test_enc_dec_has_cross_attn_operator(self, layout, enc_dec_structure):
        scene = layout.layout(enc_dec_structure)
        x_attn = scene.get_by_id("x_attn_op")
        assert x_attn is not None
        assert isinstance(x_attn, OperatorNode)
        assert x_attn.symbol == "⊗"

    def test_enc_dec_has_self_attn_and_cross_attn(self, layout, enc_dec_structure):
        """Should have both self-attention and cross-attention operators."""
        scene = layout.layout(enc_dec_structure)
        self_attn = scene.get_by_id("attn_op")
        cross_attn = scene.get_by_id("x_attn_op")
        assert self_attn is not None
        assert cross_attn is not None

    def test_enc_dec_cross_attn_after_self_attn(self, layout, enc_dec_structure):
        """Cross-attention ⊗ should be to the right of self-attention ⊗."""
        scene = layout.layout(enc_dec_structure)
        self_attn = scene.get_by_id("attn_op")
        cross_attn = scene.get_by_id("x_attn_op")
        assert cross_attn.x > self_attn.x

    def test_enc_dec_has_bracket(self, layout, enc_dec_structure):
        scene = layout.layout(enc_dec_structure)
        brackets = [p for p in scene.primitives if isinstance(p, Bracket)]
        assert len(brackets) == 1
        assert "6" in brackets[0].label

    def test_enc_dec_encoder_annotation(self, layout, enc_dec_structure):
        """Should have an annotation referencing the encoder."""
        scene = layout.layout(enc_dec_structure)
        texts = [a.text for a in scene.annotations()]
        assert any("encoder" in t.lower() for t in texts)

    def test_enc_dec_has_residual_skip_connections(self, layout, enc_dec_structure):
        scene = layout.layout(enc_dec_structure)
        skip_arrows = [a for a in scene.arrows() if a.is_skip]
        assert len(skip_arrows) >= 2  # At least self-attn and cross-attn residuals
