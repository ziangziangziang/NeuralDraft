"""PyTorch FX ingestor.

Uses ``torch.fx.symbolic_trace`` to convert an ``nn.Module`` into a
:class:`~neuraldraft.ingestors.graph.LogicalGraph`.

Falls back to a ``named_modules()`` walk if symbolic tracing fails (e.g.,
for models with dynamic control flow).

Requires: ``pip install neuraldraft[torch]``
"""

from __future__ import annotations

import re

from neuraldraft.ingestors.graph import Edge, LogicalGraph, Node, NodeType


# ---------------------------------------------------------------------------
# Module class name → NodeType mapping
# ---------------------------------------------------------------------------

_CLASS_TO_NODE_TYPE: dict[str, NodeType] = {
    "Linear": NodeType.LINEAR,
    "Embedding": NodeType.EMBEDDING,
    "MultiheadAttention": NodeType.ATTENTION,
    "LayerNorm": NodeType.NORM,
    "BatchNorm1d": NodeType.NORM,
    "BatchNorm2d": NodeType.NORM,
    "GroupNorm": NodeType.NORM,
    "RMSNorm": NodeType.NORM,
    "GELU": NodeType.ACTIVATION,
    "ReLU": NodeType.ACTIVATION,
    "SiLU": NodeType.ACTIVATION,
    "Softmax": NodeType.ACTIVATION,
    "Conv1d": NodeType.CONV,
    "Conv2d": NodeType.CONV,
    "ConvTranspose2d": NodeType.CONV,
    "MaxPool2d": NodeType.POOL,
    "AvgPool2d": NodeType.POOL,
    "AdaptiveAvgPool2d": NodeType.POOL,
}


def _class_name_to_node_type(class_name: str) -> NodeType:
    """Map a module class name to a NodeType."""
    for key, ntype in _CLASS_TO_NODE_TYPE.items():
        if key.lower() in class_name.lower():
            return ntype
    return NodeType.UNKNOWN


def _module_meta(module) -> dict:
    """Extract shape/size metadata from a known module type."""
    meta: dict = {}
    class_name = type(module).__name__

    if hasattr(module, "weight") and module.weight is not None:
        meta["weight_shape"] = list(module.weight.shape)
        if len(module.weight.shape) >= 2:
            meta["hidden_size"] = module.weight.shape[-1]

    if hasattr(module, "in_features"):
        meta["in_features"] = module.in_features
    if hasattr(module, "out_features"):
        meta["out_features"] = module.out_features
    if hasattr(module, "num_heads"):
        meta["num_heads"] = module.num_heads
    if hasattr(module, "normalized_shape"):
        meta["normalized_shape"] = list(module.normalized_shape)
    if hasattr(module, "num_embeddings"):
        meta["vocab_size"] = module.num_embeddings
    if hasattr(module, "embedding_dim"):
        meta["hidden_size"] = module.embedding_dim

    # Count all learnable parameters (weights + biases)
    try:
        param_count = sum(p.numel() for p in module.parameters())
        if param_count > 0:
            meta["param_count"] = param_count
    except Exception:
        pass

    return meta


def from_pytorch(model) -> LogicalGraph:
    """Convert a ``torch.nn.Module`` to a :class:`~neuraldraft.ingestors.graph.LogicalGraph`.

    First attempts ``torch.fx.symbolic_trace``.  If that raises (e.g., for
    models with dynamic control flow), falls back to ``named_modules()`` walk.

    Args:
        model: A ``torch.nn.Module`` instance.

    Returns:
        A :class:`~neuraldraft.ingestors.graph.LogicalGraph`.

    Raises:
        ImportError: If ``torch`` is not installed.
    """
    try:
        import torch
        import torch.fx as fx
    except ImportError as exc:
        raise ImportError(
            "PyTorch ingestion requires `torch`.\n"
            "Install with: pip install neuraldraft[torch]"
        ) from exc

    try:
        traced = fx.symbolic_trace(model)
        return _fx_graph_to_logical(traced)
    except Exception:
        # Fall back to named_modules walk
        return _named_modules_to_logical(model)


def _fx_graph_to_logical(traced) -> LogicalGraph:
    """Convert a traced ``torch.fx.GraphModule`` to a LogicalGraph."""
    g = LogicalGraph()
    prev_id: str | None = None

    for node in traced.graph.nodes:
        if node.op in ("placeholder", "output"):
            continue

        node_id = node.name
        class_name = ""

        # Try to get the target module's class name
        if node.op == "call_module":
            module = dict(traced.named_modules()).get(node.target, None)
            if module is not None:
                class_name = type(module).__name__
                meta = _module_meta(module)
            else:
                meta = {}
        else:
            meta = {}

        node_type = _class_name_to_node_type(class_name) if class_name else NodeType.UNKNOWN
        label = class_name if class_name else node.name

        graph_node = Node(id=node_id, type=node_type, label=label, meta=meta)
        g.add_node(graph_node)

        if prev_id is not None:
            g.add_edge(Edge(src=prev_id, dst=node_id))
        prev_id = node_id

    return g


def _named_modules_to_logical(model) -> LogicalGraph:
    """Build a LogicalGraph from ``model.named_modules()`` (fallback path)."""
    import torch.nn as nn

    g = LogicalGraph()
    prev_id: str | None = None

    for name, module in model.named_modules():
        # Skip the root module and containers that only hold children
        if name == "" or isinstance(module, nn.Sequential):
            continue
        # Skip intermediate containers that have named sub-children
        children = list(module.named_children())
        if children:
            continue

        node_id = name.replace(".", "_")
        class_name = type(module).__name__
        node_type = _class_name_to_node_type(class_name)
        meta = _module_meta(module)

        graph_node = Node(id=node_id, type=node_type, label=class_name, meta=meta)
        try:
            g.add_node(graph_node)
        except ValueError:
            # Duplicate id — append a suffix
            node_id = f"{node_id}_{id(module)}"
            graph_node = Node(id=node_id, type=node_type, label=class_name, meta=meta)
            g.add_node(graph_node)

        if prev_id is not None:
            g.add_edge(Edge(src=prev_id, dst=node_id))
        prev_id = node_id

    return g
