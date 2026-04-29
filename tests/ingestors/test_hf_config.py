"""Tests for HuggingFace config ingestor."""

import pytest
from neuraldraft.ingestors.hf_config import from_config_dict, _detect_template
from neuraldraft.ingestors.graph import NodeType


class TestDetectTemplate:
    def test_llama_maps_to_transformer(self):
        assert _detect_template("llama") == "transformer"

    def test_mixtral_maps_to_moe(self):
        assert _detect_template("mixtral") == "moe"

    def test_unknown_defaults_to_transformer(self):
        assert _detect_template("mystery_model") == "transformer"

    def test_case_insensitive(self):
        assert _detect_template("LLaMA") == "transformer"


class TestFromConfigDict:
    def _gpt2_config(self, **overrides):
        base = {
            "model_type": "gpt2",
            "n_layer": 12,
            "n_embd": 768,
            "n_head": 12,
        }
        base.update(overrides)
        return base

    def test_produces_three_nodes(self):
        graph = from_config_dict(self._gpt2_config())
        assert len(graph) == 3  # embedding, block, lm_head

    def test_embedding_node_exists(self):
        graph = from_config_dict(self._gpt2_config())
        assert "embedding" in graph
        assert graph.get_node("embedding").type == NodeType.EMBEDDING

    def test_block_repeat_count(self):
        graph = from_config_dict(self._gpt2_config(n_layer=24))
        block = graph.get_node("transformer_block")
        assert block.meta["repeat"] == 24

    def test_hidden_size_propagated(self):
        graph = from_config_dict(self._gpt2_config(n_embd=512))
        block = graph.get_node("transformer_block")
        assert block.meta["hidden_size"] == 512

    def test_moe_metadata(self):
        config = {
            "model_type": "mixtral",
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_local_experts": 8,
            "num_experts_per_tok": 2,
        }
        graph = from_config_dict(config)
        block = graph.get_node("transformer_block")
        assert block.meta.get("num_experts") == 8

    def test_edges_are_linear(self):
        graph = from_config_dict(self._gpt2_config())
        edges = graph.edges
        srcs = {e.src for e in edges}
        dsts = {e.dst for e in edges}
        assert "embedding" in srcs
        assert "lm_head" in dsts
