"""Tests for neuraldraft.structure — the architecture-aware structure builder."""

from __future__ import annotations

import pytest

from neuraldraft.structure import (
    _count_active_params,
    _count_params,
    _detect_block_type,
    build_structure,
)


# -------------------------------------------------------------------
# Block-type detection
# -------------------------------------------------------------------

class TestDetectBlockType:
    """Test _detect_block_type with dict configs."""

    def test_known_model_type_llama(self):
        assert _detect_block_type({"model_type": "llama"}) == "transformer"

    def test_known_model_type_qwen3_moe(self):
        assert _detect_block_type({"model_type": "qwen3_moe"}) == "moe_transformer"

    def test_known_model_type_mixtral(self):
        assert _detect_block_type({"model_type": "mixtral"}) == "moe_transformer"

    def test_known_model_type_t5(self):
        assert _detect_block_type({"model_type": "t5"}) == "encoder_decoder"

    def test_heuristic_moe_from_num_experts(self):
        assert _detect_block_type({"model_type": "custom_moe",
                                   "num_local_experts": 16}) == "moe_transformer"

    def test_heuristic_encoder_decoder(self):
        assert _detect_block_type({"model_type": "custom_enc_dec",
                                   "is_encoder_decoder": True}) == "encoder_decoder"

    def test_default_fallback_transformer(self):
        assert _detect_block_type({"model_type": "unknown_thing"}) == "transformer"

    def test_empty_dict_returns_transformer(self):
        assert _detect_block_type({}) == "transformer"


# -------------------------------------------------------------------
# Dense transformer
# -------------------------------------------------------------------

class TestBuildTransformerStructure:
    """Test build_structure for a dense transformer config."""

    @pytest.fixture()
    def llama_cfg(self):
        return {
            "model_type": "llama",
            "hidden_size": 2048,
            "num_hidden_layers": 16,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "intermediate_size": 5504,
            "vocab_size": 32000,
            "attention_bias": False,
            "rope_theta": 10000.0,
            "max_position_embeddings": 2048,
        }

    def test_top_level_keys(self, llama_cfg):
        s = build_structure(llama_cfg, "test/llama")
        assert "model" in s
        assert "architecture" in s
        assert "execution_graph" in s
        assert s["model"] == "test/llama"

    def test_block_type_is_transformer(self, llama_cfg):
        s = build_structure(llama_cfg)
        assert s["architecture"]["block_type"] == "transformer"
        assert s["architecture"]["is_moe"] is False

    def test_num_hidden_layers(self, llama_cfg):
        s = build_structure(llama_cfg)
        assert s["architecture"]["num_hidden_layers"] == 16

    def test_gqa_ratio(self, llama_cfg):
        s = build_structure(llama_cfg)
        assert s["architecture"]["gqa_ratio"] == 4  # 32 / 8

    def test_exec_graph_length(self, llama_cfg):
        s = build_structure(llama_cfg)
        eg = s["execution_graph"]
        assert len(eg) == 4  # embed, block, norm, lm_head

    def test_embed_has_shape(self, llama_cfg):
        s = build_structure(llama_cfg)
        embed = s["execution_graph"][0]
        assert embed["type"] == "embedding"
        assert embed["weights"][0]["shape"] == [32000, 2048]

    def test_block_has_submodules(self, llama_cfg):
        s = build_structure(llama_cfg)
        block = s["execution_graph"][1]
        assert block["repeat"] == 16
        assert len(block["submodules"]) >= 10

    def test_q_proj_shape(self, llama_cfg):
        s = build_structure(llama_cfg)
        block = s["execution_graph"][1]
        q = [sm for sm in block["submodules"] if "q_proj" in sm["name"]][0]
        # Q dim = num_heads * head_dim = 32 * 64 = 2048
        assert q["weights"][0]["shape"] == [2048, 2048]

    def test_k_proj_shape_reflects_gqa(self, llama_cfg):
        s = build_structure(llama_cfg)
        block = s["execution_graph"][1]
        k = [sm for sm in block["submodules"] if "k_proj" in sm["name"]][0]
        # KV dim = num_kv_heads * head_dim = 8 * 64 = 512
        assert k["weights"][0]["shape"] == [512, 2048]

    def test_ffn_gate_proj_shape(self, llama_cfg):
        s = build_structure(llama_cfg)
        block = s["execution_graph"][1]
        gate = [sm for sm in block["submodules"] if sm["name"] == "mlp.gate_proj"][0]
        assert gate["weights"][0]["shape"] == [5504, 2048]

    def test_total_params_positive(self, llama_cfg):
        s = build_structure(llama_cfg)
        assert s["architecture"]["estimated_total_params"] > 0

    def test_active_equals_total_for_dense(self, llama_cfg):
        s = build_structure(llama_cfg)
        arch = s["architecture"]
        assert arch["estimated_total_params"] == arch["estimated_active_params_per_token"]

    def test_lm_head_shape(self, llama_cfg):
        s = build_structure(llama_cfg)
        head = s["execution_graph"][-1]
        assert head["weights"][0]["shape"] == [32000, 2048]


# -------------------------------------------------------------------
# MoE transformer
# -------------------------------------------------------------------

class TestBuildMoEStructure:
    """Test build_structure for a MoE transformer config."""

    @pytest.fixture()
    def qwen_moe_cfg(self):
        return {
            "model_type": "qwen3_moe",
            "hidden_size": 2048,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "vocab_size": 151936,
            "num_local_experts": 64,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 1024,
            "shared_expert_intermediate_size": 4096,
        }

    def test_block_type_is_moe(self, qwen_moe_cfg):
        s = build_structure(qwen_moe_cfg)
        assert s["architecture"]["block_type"] == "moe_transformer"
        assert s["architecture"]["is_moe"] is True

    def test_num_experts(self, qwen_moe_cfg):
        s = build_structure(qwen_moe_cfg)
        assert s["architecture"]["num_experts"] == 64

    def test_router_in_submodules(self, qwen_moe_cfg):
        s = build_structure(qwen_moe_cfg)
        block = s["execution_graph"][1]
        router = [sm for sm in block["submodules"] if sm["name"] == "mlp.gate"][0]
        assert router["type"] == "linear_no_bias"
        # Router shape: [num_experts, hidden_size]
        assert router["weights"][0]["shape"] == [64, 2048]

    def test_expert_block_has_repeat(self, qwen_moe_cfg):
        s = build_structure(qwen_moe_cfg)
        block = s["execution_graph"][1]
        expert = [sm for sm in block["submodules"]
                  if sm["type"] == "moe_expert_ffn"][0]
        assert expert["repeat"] == 64

    def test_expert_gate_proj_shape(self, qwen_moe_cfg):
        s = build_structure(qwen_moe_cfg)
        block = s["execution_graph"][1]
        expert = [sm for sm in block["submodules"]
                  if sm["type"] == "moe_expert_ffn"][0]
        # gate_proj: [moe_ffn, H]
        assert expert["weights"][0]["shape"] == [1024, 2048]

    def test_shared_expert_present(self, qwen_moe_cfg):
        s = build_structure(qwen_moe_cfg)
        block = s["execution_graph"][1]
        shared = [sm for sm in block["submodules"]
                  if sm["type"] == "shared_expert_ffn"]
        assert len(shared) == 1
        assert shared[0]["weights"][0]["shape"] == [4096, 2048]

    def test_active_less_than_total(self, qwen_moe_cfg):
        s = build_structure(qwen_moe_cfg)
        arch = s["architecture"]
        # 8 active of 64 → active << total
        assert arch["estimated_active_params_per_token"] < arch["estimated_total_params"]

    def test_shared_expert_flag(self, qwen_moe_cfg):
        s = build_structure(qwen_moe_cfg)
        assert s["architecture"]["shared_expert"] is True
        assert s["architecture"]["shared_expert_intermediate_size"] == 4096

    def test_no_shared_expert_when_absent(self, qwen_moe_cfg):
        del qwen_moe_cfg["shared_expert_intermediate_size"]
        s = build_structure(qwen_moe_cfg)
        assert s["architecture"]["shared_expert"] is False


# -------------------------------------------------------------------
# Encoder-decoder
# -------------------------------------------------------------------

class TestBuildEncoderDecoderStructure:

    @pytest.fixture()
    def t5_cfg(self):
        return {
            "model_type": "t5",
            "hidden_size": 768,
            "d_model": 768,
            "num_layers": 6,
            "num_decoder_layers": 6,
            "num_heads": 12,
            "d_ff": 2048,
            "vocab_size": 32128,
        }

    def test_block_type(self, t5_cfg):
        s = build_structure(t5_cfg)
        assert s["architecture"]["block_type"] == "encoder_decoder"

    def test_encoder_decoder_layers(self, t5_cfg):
        s = build_structure(t5_cfg)
        assert s["architecture"]["num_encoder_layers"] == 6
        assert s["architecture"]["num_decoder_layers"] == 6

    def test_exec_graph_has_5_entries(self, t5_cfg):
        s = build_structure(t5_cfg)
        eg = s["execution_graph"]
        assert len(eg) == 5  # enc_embed, enc_block, dec_embed, dec_block, lm_head

    def test_decoder_has_cross_attn_block_type(self, t5_cfg):
        s = build_structure(t5_cfg)
        dec_block = s["execution_graph"][3]
        assert dec_block["type"] == "cross_attn_transformer_block"

    def test_decoder_has_cross_attn_submodules(self, t5_cfg):
        s = build_structure(t5_cfg)
        dec_block = s["execution_graph"][3]
        names = [sm["name"] for sm in dec_block["submodules"]]
        assert "cross_attn.q_proj" in names
        assert "cross_attn.k_proj" in names


# -------------------------------------------------------------------
# Conv block (minimal)
# -------------------------------------------------------------------

class TestBuildConvStructure:

    def test_block_type_conv(self):
        cfg = {"model_type": "unet", "in_channels": 4, "out_channels": 4,
               "block_out_channels": [320], "layers_per_block": 2}
        s = build_structure(cfg)
        assert s["architecture"]["block_type"] == "conv"

    def test_conv_exec_graph(self):
        cfg = {"model_type": "unet", "in_channels": 4, "out_channels": 4,
               "block_out_channels": [320], "layers_per_block": 3}
        s = build_structure(cfg)
        eg = s["execution_graph"]
        assert len(eg) == 3  # conv_in, block, conv_out
        assert eg[1]["repeat"] == 3


# -------------------------------------------------------------------
# Param counting
# -------------------------------------------------------------------

class TestParamCounting:

    def test_count_params_simple(self):
        modules = [
            {"weights": [{"shape": [100, 200]}]},
            {"weights": [{"shape": [50]}]},
        ]
        assert _count_params(modules) == 100 * 200 + 50

    def test_count_params_with_repeat(self):
        modules = [
            {"weights": [{"shape": [100, 200]}], "repeat": 3},
        ]
        assert _count_params(modules) == 3 * 100 * 200

    def test_count_active_params_moe(self):
        expert = {
            "type": "moe_expert_ffn",
            "repeat": 8,
            "weights": [{"shape": [100, 200]}],
        }
        modules = [
            {"weights": [], "submodules": [expert]},
        ]
        # 8 experts total, top-2 active → active_repeat = 1 * 2 = 2
        total = _count_params(modules)
        active = _count_active_params(modules, num_experts_per_tok=2)
        assert total == 8 * 100 * 200
        assert active == 2 * 100 * 200


# -------------------------------------------------------------------
# build_structure from nd.* top-level import
# -------------------------------------------------------------------

class TestTopLevelExport:

    def test_import_from_neuraldraft(self):
        import neuraldraft as nd
        assert hasattr(nd, "build_structure")

    def test_visualizer_static_method(self):
        import neuraldraft as nd
        cfg = {"model_type": "llama", "hidden_size": 128,
               "num_hidden_layers": 2, "num_attention_heads": 4,
               "intermediate_size": 256, "vocab_size": 100}
        s = nd.Visualizer.build_structure(cfg, "tiny")
        assert s["architecture"]["block_type"] == "transformer"
