"""Logical graph data model.

Every architecture ingestor (PyTorch FX, GGUF, HuggingFace, etc.) produces
a :class:`LogicalGraph` instance.  The layout engine consumes this graph to
assign 3D positions to blocks and construct a :class:`~neuraldraft.core.primitives.Scene`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterator


class NodeType(Enum):
    """Semantic type of a single node in the architecture graph."""

    EMBEDDING = "embedding"
    LINEAR = "linear"
    ATTENTION = "attention"
    NORM = "norm"
    ACTIVATION = "activation"
    CONV = "conv"
    POOL = "pool"
    ROUTER = "router"      # MoE router
    EXPERT = "expert"      # MoE expert block
    VAE_ENCODER = "vae_encoder"
    VAE_DECODER = "vae_decoder"
    BOTTLENECK = "bottleneck"
    UPSAMPLE = "upsample"
    DOWNSAMPLE = "downsample"
    OUTPUT_HEAD = "output_head"
    # Diffusion / DiT-specific types
    PATCH_EMBED = "patch_embed"        # Patchify (ViT-style input projection)
    TIMESTEP_EMBED = "timestep_embed"  # Timestep/noise-level MLP embedding
    MODULATION = "modulation"          # adaLN-Zero or adaGN scale/shift block
    CONDITIONING = "conditioning"      # Class / text conditioning embedding
    CROSS_ATTN = "cross_attn"          # Cross-attention (distinct from self-attention)
    UNKNOWN = "unknown"


@dataclass
class Node:
    """A single architectural unit (layer, sublayer, or macro-block).

    Args:
        id: Unique string identifier within the graph.
        type: Semantic type classification.
        label: Human-readable display label.
        meta: Arbitrary key→value metadata (e.g. hidden_size, num_heads, etc.).
    """

    id: str
    type: NodeType = NodeType.UNKNOWN
    label: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.label:
            self.label = self.id


@dataclass
class Edge:
    """A directed connection between two nodes.

    Args:
        src: Source node id.
        dst: Destination node id.
        label: Optional edge annotation (e.g. tensor shape).
        is_skip: True for residual / skip connections.
    """

    src: str
    dst: str
    label: str = ""
    is_skip: bool = False


@dataclass
class AbbreviatedStack:
    """Represents N repeated identical nodes collapsed into one visual unit.

    Produced by :func:`~neuraldraft.layout.folding.fold_graph`.

    Args:
        representative_node: The template node all copies share.
        count: How many identical nodes this stack compresses.
        label: Display label (default: '× {count}').
    """

    representative_node: Node
    count: int = 1
    label: str = ""

    def __post_init__(self) -> None:
        if not self.label:
            self.label = f"× {self.count}"


class LogicalGraph:
    """A directed graph of :class:`Node` and :class:`Edge` objects.

    Provides O(1) node and edge lookup, successor/predecessor traversal,
    and simple serialization to/from dict.
    """

    def __init__(self) -> None:
        self._nodes: dict[str, Node] = {}
        self._edges: list[Edge] = []
        self._successors: dict[str, list[str]] = {}
        self._predecessors: dict[str, list[str]] = {}

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add_node(self, node: Node) -> None:
        """Add a node to the graph.  Raises ValueError if id already exists."""
        if node.id in self._nodes:
            raise ValueError(f"Node id '{node.id}' already exists in graph.")
        self._nodes[node.id] = node
        self._successors[node.id] = []
        self._predecessors[node.id] = []

    def add_edge(self, edge: Edge) -> None:
        """Add a directed edge.  Both src and dst must already be nodes."""
        if edge.src not in self._nodes:
            raise ValueError(f"Source node '{edge.src}' not in graph.")
        if edge.dst not in self._nodes:
            raise ValueError(f"Destination node '{edge.dst}' not in graph.")
        self._edges.append(edge)
        self._successors[edge.src].append(edge.dst)
        self._predecessors[edge.dst].append(edge.src)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    @property
    def nodes(self) -> list[Node]:
        return list(self._nodes.values())

    @property
    def edges(self) -> list[Edge]:
        return list(self._edges)

    def get_node(self, id: str) -> Node:
        return self._nodes[id]

    def successors(self, node_id: str) -> list[Node]:
        return [self._nodes[nid] for nid in self._successors.get(node_id, [])]

    def predecessors(self, node_id: str) -> list[Node]:
        return [self._nodes[nid] for nid in self._predecessors.get(node_id, [])]

    def topological_order(self) -> list[Node]:
        """Return nodes in topological order (Kahn's algorithm).

        Raises RuntimeError if the graph contains cycles.
        """
        in_degree = {nid: len(preds) for nid, preds in self._predecessors.items()}
        queue = [nid for nid, deg in in_degree.items() if deg == 0]
        result: list[Node] = []
        while queue:
            nid = queue.pop(0)
            result.append(self._nodes[nid])
            for succ_id in self._successors[nid]:
                in_degree[succ_id] -= 1
                if in_degree[succ_id] == 0:
                    queue.append(succ_id)
        if len(result) != len(self._nodes):
            raise RuntimeError("LogicalGraph contains a cycle — topological sort failed.")
        return result

    def __len__(self) -> int:
        return len(self._nodes)

    def __contains__(self, node_id: str) -> bool:
        return node_id in self._nodes

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "nodes": [
                {"id": n.id, "type": n.type.value, "label": n.label, "meta": n.meta}
                for n in self._nodes.values()
            ],
            "edges": [
                {"src": e.src, "dst": e.dst, "label": e.label, "is_skip": e.is_skip}
                for e in self._edges
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LogicalGraph":
        g = cls()
        for nd in data.get("nodes", []):
            g.add_node(Node(
                id=nd["id"],
                type=NodeType(nd.get("type", "unknown")),
                label=nd.get("label", ""),
                meta=nd.get("meta", {}),
            ))
        for ed in data.get("edges", []):
            g.add_edge(Edge(
                src=ed["src"],
                dst=ed["dst"],
                label=ed.get("label", ""),
                is_skip=ed.get("is_skip", False),
            ))
        return g
