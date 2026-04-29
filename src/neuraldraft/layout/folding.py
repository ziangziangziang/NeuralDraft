"""Semantic folding — collapse repetitive node sequences into AbbreviatedStacks.

Many neural networks (e.g., transformers) have dozens of nearly-identical
blocks.  Rendering all of them produces unreadable diagrams.  This module
detects such repetitions in a :class:`~neuraldraft.ingestors.graph.LogicalGraph`
and collapses them into single abbreviated nodes.
"""

from __future__ import annotations

from neuraldraft.ingestors.graph import (
    AbbreviatedStack,
    Edge,
    LogicalGraph,
    Node,
    NodeType,
)


def detect_repetitions(
    graph: LogicalGraph,
    min_repeat: int = 2,
) -> list[tuple[str, int]]:
    """Find nodes that have a ``repeat`` or ``abbreviated`` meta flag.

    Ingestors (HF config, GGUF) set ``node.meta["repeat"] = N`` and
    ``node.meta["abbreviated"] = True`` on collapsed blocks.  This function
    surfaces those annotations.

    For future use: this function can be extended with a graph-walk algorithm
    that detects structurally identical subgraphs in un-annotated FX graphs.

    Args:
        graph: The logical graph to inspect.
        min_repeat: Minimum repetition count to consider worth abbreviating.

    Returns:
        List of ``(node_id, repeat_count)`` tuples for nodes that should
        be displayed as abbreviated stacks.
    """
    result: list[tuple[str, int]] = []
    for node in graph.nodes:
        repeat = node.meta.get("repeat", 1)
        if repeat >= min_repeat and node.meta.get("abbreviated", False):
            result.append((node.id, repeat))
    return result


def fold_graph(graph: LogicalGraph, min_repeat: int = 2) -> LogicalGraph:
    """Return a new LogicalGraph with repeated nodes collapsed.

    Nodes annotated with ``meta["repeat"] = N`` are kept as-is in the new graph
    (the layout engine handles them as stacked visuals).  No structural changes
    are made to nodes without the annotation.

    This is a lightweight annotation-based pass.  A full structural-equivalence
    detection pass (to handle un-annotated repeats from FX tracing) is planned
    for a future milestone.

    Args:
        graph: Input graph.
        min_repeat: Minimum repetition count below which folding is skipped.

    Returns:
        A new :class:`~neuraldraft.ingestors.graph.LogicalGraph`.
    """
    new_graph = LogicalGraph()

    for node in graph.nodes:
        repeat = node.meta.get("repeat", 1)
        if repeat >= min_repeat and node.meta.get("abbreviated", True):
            # Keep the node; label it with the stack count
            folded = Node(
                id=node.id,
                type=node.type,
                label=node.label,
                meta={**node.meta, "stack_label": f"× {repeat}"},
            )
            new_graph.add_node(folded)
        else:
            new_graph.add_node(Node(
                id=node.id,
                type=node.type,
                label=node.label,
                meta=dict(node.meta),
            ))

    for edge in graph.edges:
        new_graph.add_edge(Edge(
            src=edge.src,
            dst=edge.dst,
            label=edge.label,
            is_skip=edge.is_skip,
        ))

    return new_graph
