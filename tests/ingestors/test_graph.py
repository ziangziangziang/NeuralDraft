"""Tests for the LogicalGraph data model."""

import pytest
from neuraldraft.ingestors.graph import Edge, LogicalGraph, Node, NodeType


def _make_graph() -> LogicalGraph:
    g = LogicalGraph()
    g.add_node(Node(id="a", type=NodeType.EMBEDDING, label="Embedding"))
    g.add_node(Node(id="b", type=NodeType.ATTENTION, label="Attention"))
    g.add_node(Node(id="c", type=NodeType.OUTPUT_HEAD, label="Head"))
    g.add_edge(Edge(src="a", dst="b"))
    g.add_edge(Edge(src="b", dst="c"))
    return g


class TestLogicalGraph:
    def test_node_count(self):
        g = _make_graph()
        assert len(g) == 3

    def test_contains(self):
        g = _make_graph()
        assert "a" in g
        assert "z" not in g

    def test_successors(self):
        g = _make_graph()
        succs = g.successors("a")
        assert len(succs) == 1
        assert succs[0].id == "b"

    def test_predecessors(self):
        g = _make_graph()
        preds = g.predecessors("c")
        assert len(preds) == 1
        assert preds[0].id == "b"

    def test_topological_order(self):
        g = _make_graph()
        order = g.topological_order()
        ids = [n.id for n in order]
        assert ids.index("a") < ids.index("b")
        assert ids.index("b") < ids.index("c")

    def test_duplicate_node_raises(self):
        g = LogicalGraph()
        g.add_node(Node(id="x"))
        with pytest.raises(ValueError):
            g.add_node(Node(id="x"))

    def test_edge_missing_src_raises(self):
        g = LogicalGraph()
        g.add_node(Node(id="a"))
        with pytest.raises(ValueError):
            g.add_edge(Edge(src="missing", dst="a"))

    def test_edge_missing_dst_raises(self):
        g = LogicalGraph()
        g.add_node(Node(id="a"))
        with pytest.raises(ValueError):
            g.add_edge(Edge(src="a", dst="missing"))

    def test_serialization_roundtrip(self):
        g = _make_graph()
        data = g.to_dict()
        g2 = LogicalGraph.from_dict(data)
        assert len(g2) == 3
        assert "b" in g2
        assert g2.get_node("b").type == NodeType.ATTENTION

    def test_skip_edge(self):
        g = LogicalGraph()
        g.add_node(Node(id="a"))
        g.add_node(Node(id="b"))
        g.add_edge(Edge(src="a", dst="b", is_skip=True))
        assert g.edges[0].is_skip is True

    def test_no_edges_topological(self):
        g = LogicalGraph()
        g.add_node(Node(id="x"))
        order = g.topological_order()
        assert len(order) == 1

    def test_cycle_raises(self):
        g = LogicalGraph()
        g.add_node(Node(id="a"))
        g.add_node(Node(id="b"))
        g.add_edge(Edge(src="a", dst="b"))
        g.add_edge(Edge(src="b", dst="a"))
        with pytest.raises(RuntimeError):
            g.topological_order()
