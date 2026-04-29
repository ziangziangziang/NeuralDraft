"""Tests for the canonical architecture spec pipeline."""

from __future__ import annotations

import neuraldraft as nd
from neuraldraft.architecture import (
    architecture_template_for_model_type,
    block_type_for_model_type,
    build_architecture,
    spec_to_graph,
)


def test_dense_decoder_spec_round_trips_to_graph():
    spec = build_architecture({
        "model_type": "llama",
        "hidden_size": 1024,
        "num_hidden_layers": 8,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "intermediate_size": 4096,
        "vocab_size": 32000,
    })
    assert spec["family"] == "decoder"
    assert spec["template"] == "transformer"
    assert spec["attention"]["gqa"] is True

    graph = spec_to_graph(spec)
    assert graph.get_node("embedding").meta["architecture_template"] == "transformer"
    assert graph.get_node("transformer_block").meta["num_kv_heads"] == 4


def test_moe_spec_tracks_total_and_active_params():
    spec = build_architecture({
        "model_type": "qwen3_moe",
        "hidden_size": 2048,
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "vocab_size": 151936,
        "num_local_experts": 64,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 1024,
        "shared_expert_intermediate_size": 4096,
    })
    assert spec["family"] == "moe_decoder"
    assert spec["routing"]["num_experts"] == 64
    assert spec["routing"]["top_k"] == 8
    assert spec["routing"]["shared_experts"] == 1
    assert spec["routing"]["active_params"] < spec["routing"]["total_params"]


def test_registry_covers_modern_families():
    assert architecture_template_for_model_type("deepseek_v3") == "deepseek_v3"
    assert architecture_template_for_model_type("llama4") == "hybrid_moe"
    assert architecture_template_for_model_type("t5") == "encoder_decoder"
    assert architecture_template_for_model_type("mamba2") == "ssm_hybrid"
    assert block_type_for_model_type("qwen3_moe") == "moe_transformer"


def test_public_build_architecture_and_visualizer_accept_spec():
    spec = nd.build_architecture({
        "model_type": "t5",
        "d_model": 512,
        "num_layers": 4,
        "num_decoder_layers": 3,
        "num_heads": 8,
        "d_ff": 2048,
        "vocab_size": 32128,
    })
    assert spec["template"] == "encoder_decoder"
    viz = nd.Visualizer()
    viz.draw_macro(spec, template="auto")
    assert viz.scene is not None
    assert len(viz.scene.primitives) > 0

