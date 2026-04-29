"""Tests for semantic folding."""

import pytest
from neuraldraft.ingestors.graph import Edge, LogicalGraph, Node, NodeType
from neuraldraft.layout.folding import detect_repetitions, fold_graph


def _make_transformer_graph(num_layers: int) -> LogicalGraph:
    g = LogicalGraph()
    g.add_node(Node(id="embedding", type=NodeType.EMBEDDING, label="Embedding"))
    g.add_node(Node(
        id="block",
        type=NodeType.ATTENTION,
        label="Block",
        meta={"repeat": num_layers, "abbreviated": True},
    ))
    g.add_node(Node(id="head", type=NodeType.OUTPUT_HEAD, label="Head"))
    g.add_edge(Edge(src="embedding", dst="block"))
    g.add_edge(Edge(src="block", dst="head"))
    return g


class TestDetectRepetitions:
    def test_detects_annotated_block(self):
        g = _make_transformer_graph(32)
        reps = detect_repetitions(g)
        assert len(reps) == 1
        assert reps[0][0] == "block"
        assert reps[0][1] == 32

    def test_min_repeat_filter(self):
        g = _make_transformer_graph(1)
        reps = detect_repetitions(g, min_repeat=2)
        assert len(reps) == 0

    def test_no_annotations(self):
        g = LogicalGraph()
        g.add_node(Node(id="a"))
        reps = detect_repetitions(g)
        assert reps == []


class TestFoldGraph:
    def test_fold_adds_stack_label(self):
        g = _make_transformer_graph(12)
        folded = fold_graph(g)
        block = folded.get_node("block")
        assert "stack_label" in block.meta
        assert "12" in block.meta["stack_label"]

    def test_fold_preserves_node_count(self):
        g = _make_transformer_graph(12)
        folded = fold_graph(g)
        assert len(folded) == len(g)

    def test_fold_preserves_edges(self):
        g = _make_transformer_graph(12)
        folded = fold_graph(g)
        assert len(folded.edges) == len(g.edges)

    def test_fold_non_repeated_unchanged(self):
        g = _make_transformer_graph(32)
        folded = fold_graph(g)
        embed = folded.get_node("embedding")
        assert "stack_label" not in embed.meta
