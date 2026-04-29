"""Tests for the PyTorch FX ingestor.

Requires: torch (neuraldraft[torch])
"""

import pytest

torch = pytest.importorskip("torch", reason="torch not installed")
import torch.nn as nn

from neuraldraft.ingestors.pytorch_fx import from_pytorch, _named_modules_to_logical
from neuraldraft.ingestors.graph import NodeType


class TestFromPytorchFX:
    def test_sequential_node_count(self):
        model = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )
        graph = from_pytorch(model)
        assert len(graph) >= 3

    def test_linear_type_detected(self):
        model = nn.Sequential(nn.Linear(64, 32))
        graph = from_pytorch(model)
        types = {n.type for n in graph.nodes}
        assert NodeType.LINEAR in types

    def test_activation_type_detected(self):
        model = nn.Sequential(nn.Linear(64, 32), nn.ReLU())
        graph = from_pytorch(model)
        types = {n.type for n in graph.nodes}
        assert NodeType.ACTIVATION in types

    def test_edges_exist(self):
        model = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
        )
        graph = from_pytorch(model)
        assert len(graph.edges) >= 1

    def test_embedding_layer(self):
        model = nn.Sequential(nn.Embedding(1000, 128))
        graph = from_pytorch(model)
        types = {n.type for n in graph.nodes}
        assert NodeType.EMBEDDING in types

    def test_meta_hidden_size_linear(self):
        model = nn.Sequential(nn.Linear(256, 512))
        graph = from_pytorch(model)
        for node in graph.nodes:
            if node.type == NodeType.LINEAR:
                assert "hidden_size" in node.meta or "out_features" in node.meta
                break

    def test_layernorm_type(self):
        model = nn.Sequential(nn.LayerNorm(128))
        graph = from_pytorch(model)
        types = {n.type for n in graph.nodes}
        assert NodeType.NORM in types


class TestNamedModulesFallback:
    """Test the named_modules() fallback path directly."""

    def test_simple_module(self):
        model = nn.Sequential(
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, 8),
        )
        graph = _named_modules_to_logical(model)
        assert len(graph) >= 3

    def test_no_duplicate_ids(self):
        model = nn.Sequential(
            nn.Linear(32, 32),
            nn.Linear(32, 32),
            nn.Linear(32, 32),
        )
        graph = _named_modules_to_logical(model)
        ids = [n.id for n in graph.nodes]
        assert len(ids) == len(set(ids))

    def test_conv_type(self):
        model = nn.Sequential(nn.Conv2d(3, 16, 3))
        graph = _named_modules_to_logical(model)
        types = {n.type for n in graph.nodes}
        assert NodeType.CONV in types

    def test_norm_type_batchnorm(self):
        model = nn.Sequential(nn.BatchNorm2d(16))
        graph = _named_modules_to_logical(model)
        types = {n.type for n in graph.nodes}
        assert NodeType.NORM in types
