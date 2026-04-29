"""HuggingFace config.json ingestor.

Reads model configuration from a HuggingFace Hub repository (or a local
``config.json`` path) using ``transformers.AutoConfig`` and maps it to a
:class:`~neuraldraft.ingestors.graph.LogicalGraph`.

Requires: ``pip install neuraldraft[hf]``
"""

from __future__ import annotations

from neuraldraft.architecture import (
    architecture_template_for_model_type,
    build_architecture,
    spec_to_graph,
)
from neuraldraft.ingestors.graph import LogicalGraph

# ---------------------------------------------------------------------------
# Architecture → template name mapping
# ---------------------------------------------------------------------------
_MODEL_TYPE_TO_TEMPLATE: dict[str, str] = {}


def _detect_template(model_type: str) -> str:
    return architecture_template_for_model_type(model_type)


def from_huggingface(repo_id: str, token: str | None = None) -> LogicalGraph:
    """Load model structure from a HuggingFace Hub repository.

    Args:
        repo_id: HuggingFace model repository id, e.g. ``"meta-llama/Llama-2-7b-hf"``.
        token: Optional HF access token for gated repos.

    Returns:
        A :class:`~neuraldraft.ingestors.graph.LogicalGraph` representing the
        macro-structure of the model.

    Raises:
        ImportError: If ``transformers`` is not installed.
        OSError: If the repo cannot be accessed.
    """
    try:
        from transformers import AutoConfig
    except ImportError as exc:
        raise ImportError(
            "HuggingFace ingestion requires `transformers`.\n"
            "Install with: pip install neuraldraft[hf]"
        ) from exc

    cfg = AutoConfig.from_pretrained(repo_id, token=token)
    return _config_to_graph(cfg)


def from_config_dict(config_dict: dict) -> LogicalGraph:
    """Build a :class:`LogicalGraph` from a raw ``config.json`` dictionary.

    This is useful for testing or offline use without network access.

    Args:
        config_dict: A dict with the same keys as a HuggingFace ``config.json``.

    Returns:
        A :class:`~neuraldraft.ingestors.graph.LogicalGraph`.
    """
    try:
        from transformers import AutoConfig
        cfg = AutoConfig.for_model(**config_dict)
    except Exception:
        # Fall back to a duck-typed namespace
        from types import SimpleNamespace
        cfg = SimpleNamespace(**config_dict)
    return _config_to_graph(cfg)


def _config_to_graph(cfg) -> LogicalGraph:
    """Convert a transformers config object to a LogicalGraph."""
    return spec_to_graph(build_architecture(cfg))
