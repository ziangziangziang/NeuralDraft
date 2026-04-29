"""Agent skill wrapper for NeuralDraft.

Defines a JSON-schema–described tool callable by an LLM agent.
The agent can invoke :func:`run_skill` with a parameters dict to produce
a diagram file without writing any Python code.

Example agent invocation payload::

    {
        "model_source": "meta-llama/Llama-2-7b-hf",
        "source_type": "huggingface",
        "style": "paper_isometric",
        "layout": "macro",
        "output_path": "llama2.svg",
        "abbreviate_layers": true
    }
"""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# JSON schema for the agent tool
# ---------------------------------------------------------------------------

NEURALDRAFT_TOOL_SCHEMA: dict = {
    "name": "neuraldraft_generate",
    "description": (
        "Generate a publication-quality isometric neural network architecture diagram. "
        "Supports HuggingFace model repos, GGUF files, safetensors files, and freeform "
        "architecture descriptions. Output formats: SVG, PDF, PNG."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "model_source": {
                "type": "string",
                "description": (
                    "The model source: a HuggingFace repo id (e.g. 'meta-llama/Llama-2-7b-hf'), "
                    "a local file path to a .gguf or .safetensors file, "
                    "or a freeform description of the architecture."
                ),
            },
            "source_type": {
                "type": "string",
                "enum": ["huggingface", "gguf", "safetensors", "pytorch", "description"],
                "description": "The type of model_source provided.",
            },
            "style": {
                "type": "string",
                "enum": ["paper_isometric", "dark_isometric", "blueprint", "minimal_flat"],
                "default": "paper_isometric",
                "description": "Visual style preset for the diagram.",
            },
            "layout": {
                "type": "string",
                "enum": ["macro", "micro"],
                "default": "macro",
                "description": (
                    "Layout mode: 'macro' for end-to-end pipeline view, "
                    "'micro' for exploded single-module detail view."
                ),
            },
            "template": {
                "type": "string",
                "enum": ["transformer", "mmdit", "vae", "unet", "moe", "auto"],
                "default": "auto",
                "description": "Architecture template to use. 'auto' detects from model metadata.",
            },
            "output_path": {
                "type": "string",
                "description": "File path for the output diagram. Extension determines format (.svg, .pdf, .png).",
            },
            "abbreviate_layers": {
                "type": "boolean",
                "default": True,
                "description": "Collapse repeated blocks (e.g. 32 transformer layers) into labeled stacks.",
            },
            "token": {
                "type": "string",
                "description": "Optional HuggingFace access token for gated model repos.",
            },
        },
        "required": ["model_source", "source_type", "output_path"],
    },
}

# ---------------------------------------------------------------------------
# Allowed values — validated at system boundary
# ---------------------------------------------------------------------------

_VALID_SOURCE_TYPES = {"huggingface", "gguf", "safetensors", "pytorch", "description"}
_VALID_STYLES = {"paper_isometric", "dark_isometric", "blueprint", "minimal_flat"}
_VALID_LAYOUTS = {"macro", "micro"}
_VALID_TEMPLATES = {"transformer", "mmdit", "vae", "unet", "moe", "auto"}


def run_skill(params: dict[str, Any]) -> dict[str, Any]:
    """Execute the full NeuralDraft pipeline from an agent-provided parameters dict.

    Validates all inputs at the boundary before proceeding.

    Args:
        params: A dictionary matching :data:`NEURALDRAFT_TOOL_SCHEMA`.

    Returns:
        A dict with keys:
            - ``status``: ``"ok"`` or ``"error"``
            - ``output_path``: Absolute path to the generated file (on success)
            - ``summary``: Human-readable description of what was generated
            - ``error``: Error message (on failure)
    """
    # --- Input validation (boundary check) ---
    source = params.get("model_source", "").strip()
    source_type = params.get("source_type", "").strip().lower()
    output_path = params.get("output_path", "").strip()
    style_name = params.get("style", "paper_isometric").strip()
    layout_mode = params.get("layout", "macro").strip().lower()
    template = params.get("template", "auto").strip().lower()
    abbreviate = bool(params.get("abbreviate_layers", True))
    token = params.get("token", None)

    if not source:
        return {"status": "error", "error": "'model_source' is required and must not be empty."}
    if source_type not in _VALID_SOURCE_TYPES:
        return {"status": "error", "error": f"'source_type' must be one of {sorted(_VALID_SOURCE_TYPES)}."}
    if not output_path:
        return {"status": "error", "error": "'output_path' is required and must not be empty."}
    if style_name not in _VALID_STYLES:
        return {"status": "error", "error": f"'style' must be one of {sorted(_VALID_STYLES)}."}
    if layout_mode not in _VALID_LAYOUTS:
        return {"status": "error", "error": f"'layout' must be one of {sorted(_VALID_LAYOUTS)}."}
    if template not in _VALID_TEMPLATES:
        return {"status": "error", "error": f"'template' must be one of {sorted(_VALID_TEMPLATES)}."}

    # Sanitize output path — allow only .svg, .pdf, .png extensions
    import os
    ext = os.path.splitext(output_path)[1].lower()
    if ext not in {".svg", ".pdf", ".png"}:
        return {"status": "error", "error": f"'output_path' must end in .svg, .pdf, or .png. Got: {ext!r}"}

    try:
        graph = _load_graph(source, source_type, token)
        viz = _build_visualizer(graph, style_name, layout_mode,
                                None if template == "auto" else template,
                                abbreviate)
        abs_path = viz.save(output_path)
        summary = _build_summary(graph, style_name, layout_mode, abs_path)
        return {"status": "ok", "output_path": abs_path, "summary": summary}
    except ImportError as exc:
        return {"status": "error", "error": f"Missing optional dependency: {exc}"}
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


def _load_graph(source: str, source_type: str, token: str | None):
    """Dispatch to the appropriate ingestor."""
    from neuraldraft.ingestors.graph import LogicalGraph, Node, Edge, NodeType

    if source_type == "huggingface":
        from neuraldraft.ingestors.hf_config import from_huggingface
        return from_huggingface(source, token=token)
    elif source_type == "gguf":
        from neuraldraft.ingestors.gguf import from_gguf
        return from_gguf(source)
    elif source_type == "safetensors":
        from neuraldraft.ingestors.gguf import from_safetensors
        return from_safetensors(source)
    elif source_type == "pytorch":
        # source is expected to be a dotted module path: "package.module.ClassName"
        import importlib
        parts = source.rsplit(".", 1)
        if len(parts) != 2:
            raise ValueError(
                f"For source_type='pytorch', model_source must be a dotted Python path "
                f"like 'mypackage.models.MyModel'. Got: {source!r}"
            )
        mod = importlib.import_module(parts[0])
        cls = getattr(mod, parts[1])
        from neuraldraft.ingestors.pytorch_fx import from_pytorch
        return from_pytorch(cls())
    else:
        # "description" — build a generic empty graph with metadata from the string
        g = LogicalGraph()
        g.add_node(Node(id="model", type=NodeType.UNKNOWN, label=source))
        return g


def _build_visualizer(graph, style_name, layout_mode, template, abbreviate):
    """Create a Visualizer and run the appropriate draw method."""
    from neuraldraft.api import Visualizer
    viz = Visualizer(style=style_name)
    if layout_mode == "micro":
        viz.draw_micro(graph)
    else:
        viz.draw_macro(graph, abbreviate_layers=abbreviate, template=template)
    return viz


def _build_summary(graph, style_name, layout_mode, output_path) -> str:
    num_nodes = len(graph.nodes)
    return (
        f"Generated {layout_mode} diagram for {num_nodes}-node graph "
        f"using '{style_name}' style. Saved to: {output_path}"
    )
