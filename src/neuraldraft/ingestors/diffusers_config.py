"""Diffusers library config ingestor.

Reads model configuration from a HuggingFace Hub repository using the
``diffusers`` library and maps it to a
:class:`~neuraldraft.ingestors.graph.LogicalGraph`.

Supports the following diffusers model classes:

* ``DiTTransformer2DModel``   — original DiT (Peebles 2022)
* ``Transformer2DModel``      — generalised 2-D transformer (PixArt-α/Σ, …)
* ``FluxTransformer2DModel``  — Flux (single-stream variant)
* ``SD3Transformer2DModel``   — Stable Diffusion 3 (mapped to mmdit template)

Requires: ``pip install neuraldraft[hf]``  (pulls in ``diffusers`` and
``transformers``).
"""

from __future__ import annotations

from neuraldraft.ingestors.graph import Edge, LogicalGraph, Node, NodeType

# ---------------------------------------------------------------------------
# Model class → (template_name, _parse_fn) registry
# ---------------------------------------------------------------------------
# Keys are the value of ``config._class_name`` (or ``architectures[0]``) as
# stored in a diffusers ``config.json``.
_CLASS_TO_TEMPLATE: dict[str, str] = {
    "DiTTransformer2DModel":      "dit",
    "Transformer2DModel":         "dit",   # PixArt uses this class name
    "FluxTransformer2DModel":     "dit",   # Flux single-stream
    "SD3Transformer2DModel":      "mmdit", # SD3 dual-stream  → reuse mmdit
    "LTXVideoTransformer3DModel": "video_diffusion",
    "CogVideoXTransformer3DModel": "video_diffusion",
    "UNet2DConditionModel":       "unet",
    "AutoencoderKL":              "vae",
}


def from_diffusers(repo_id: str, token: str | None = None) -> LogicalGraph:
    """Load a diffusion model's structure from a HuggingFace Hub repo.

    Uses ``diffusers.ConfigMixin`` to fetch and parse the model's
    ``config.json`` without loading any weights.

    Args:
        repo_id: HuggingFace repository id, e.g.
                 ``"facebook/DiT-XL-2-256"`` or
                 ``"PixArt-alpha/PixArt-XL-2-1024-MS"``.
        token: Optional HF access token for gated repos.

    Returns:
        A :class:`~neuraldraft.ingestors.graph.LogicalGraph`.

    Raises:
        ImportError: If ``diffusers`` is not installed.
        OSError: If the repo cannot be accessed.
    """
    try:
        from huggingface_hub import hf_hub_download
        import json
        import os

        # Download config.json — works even for models that require auth
        config_path = hf_hub_download(
            repo_id=repo_id,
            filename="config.json",
            token=token,
        )
        with open(config_path) as fh:
            raw = json.load(fh)
    except ImportError as exc:
        raise ImportError(
            "Diffusers ingestion requires `huggingface_hub`.\n"
            "Install with: pip install neuraldraft[hf]"
        ) from exc

    return from_diffusers_config_dict(raw, repo_id=repo_id)


def from_diffusers_config_dict(
    config: dict,
    repo_id: str = "",
) -> LogicalGraph:
    """Build a :class:`LogicalGraph` from a raw diffusers ``config.json`` dict.

    This is the offline / test-friendly entry point that does not require
    a network connection.

    Args:
        config: Dict parsed from a diffusers model ``config.json``.
        repo_id: Optional source repo id — stored in graph metadata only.

    Returns:
        A :class:`~neuraldraft.ingestors.graph.LogicalGraph`.
    """
    # Diffusers stores the class name under ``_class_name``
    class_name = config.get("_class_name", "")
    template = _CLASS_TO_TEMPLATE.get(class_name, "dit")

    builder = _BUILDERS.get(template, _build_dit_graph)
    return builder(config, template, repo_id)


# ---------------------------------------------------------------------------
# Per-template graph builders
# ---------------------------------------------------------------------------

def _build_dit_graph(config: dict, template: str, repo_id: str) -> LogicalGraph:
    """Build a LogicalGraph for single-stream DiT / PixArt / Flux models."""
    num_layers   = config.get("num_layers", config.get("depth", 28))
    hidden_size  = config.get("hidden_size",
                   config.get("inner_dim",
                   config.get("num_attention_heads", 16) * 72))
    num_heads    = config.get("num_attention_heads", 16)
    patch_size   = config.get("patch_size", 2)
    in_channels  = config.get("in_channels", 4)
    out_channels = config.get("out_channels", config.get("in_channels", 8))
    num_classes  = config.get("num_class_embeds") or config.get("num_classes", 0)

    # Derived counts (approx — no bias / norm counted)
    attn_params  = 4 * hidden_size * hidden_size          # Q K V O
    ffn_params   = 2 * hidden_size * (hidden_size * 4)    # gate + down
    block_params = attn_params + ffn_params

    patch_params = patch_size * patch_size * in_channels * hidden_size
    head_params  = hidden_size * patch_size * patch_size * out_channels

    g = LogicalGraph()

    # 1. Patchify
    patch_node = Node(
        id="patchify",
        type=NodeType.PATCH_EMBED,
        label="Patchify",
        meta={
            "patch_size": patch_size,
            "in_channels": in_channels,
            "hidden_size": hidden_size,
            "param_count": patch_params,
            "architecture_template": template,
            "repo_id": repo_id,
        },
    )
    g.add_node(patch_node)

    # 2. Timestep embedding
    ts_node = Node(
        id="ts_embed",
        type=NodeType.TIMESTEP_EMBED,
        label="Timestep\nEmbed",
        meta={
            "hidden_size": hidden_size,
            "param_count": hidden_size * hidden_size,
        },
    )
    g.add_node(ts_node)
    g.add_edge(Edge(src="patchify", dst="ts_embed", label="t"))

    # 3. Class / text conditioning (optional)
    if num_classes and num_classes > 0:
        cls_node = Node(
            id="cls_embed",
            type=NodeType.CONDITIONING,
            label="Class\nEmbed",
            meta={
                "num_classes": num_classes,
                "hidden_size": hidden_size,
                "param_count": num_classes * hidden_size,
            },
        )
        g.add_node(cls_node)
        g.add_edge(Edge(src="ts_embed", dst="cls_embed"))
        last_cond_id = "cls_embed"
    else:
        last_cond_id = "ts_embed"

    # 4. Transformer blocks (abbreviated as a single stack node)
    block_node = Node(
        id="dit_blocks",
        type=NodeType.ATTENTION,
        label=f"DiT Block\n(d={hidden_size}, h={num_heads})",
        meta={
            "hidden_size": hidden_size,
            "num_heads": num_heads,
            "param_count": block_params,
            "repeat": num_layers,
            "abbreviated": True,
            "architecture_template": template,
        },
    )
    g.add_node(block_node)
    g.add_edge(Edge(src="patchify", dst="dit_blocks"))
    g.add_edge(Edge(src=last_cond_id, dst="dit_blocks",
                    label="γ, β", is_skip=True))  # adaLN modulation

    # 5. Final LayerNorm
    ln_node = Node(
        id="final_ln",
        type=NodeType.NORM,
        label="Final LN",
        meta={"hidden_size": hidden_size, "param_count": 2 * hidden_size},
    )
    g.add_node(ln_node)
    g.add_edge(Edge(src="dit_blocks", dst="final_ln"))

    # 6. Linear prediction head  +  Unpatchify
    head_node = Node(
        id="linear_head",
        type=NodeType.OUTPUT_HEAD,
        label="Linear\n(predict ε)",
        meta={
            "hidden_size": hidden_size,
            "out_channels": out_channels,
            "param_count": head_params,
        },
    )
    g.add_node(head_node)
    g.add_edge(Edge(src="final_ln", dst="linear_head"))

    unpatch_node = Node(
        id="unpatchify",
        type=NodeType.OUTPUT_HEAD,
        label="Unpatchify",
        meta={
            "patch_size": patch_size,
            "hidden_size": hidden_size,
            "param_count": 0,
        },
    )
    g.add_node(unpatch_node)
    g.add_edge(Edge(src="linear_head", dst="unpatchify"))

    return g


def _build_mmdit_graph(config: dict, template: str, repo_id: str) -> LogicalGraph:
    """Build a LogicalGraph for dual-stream MMDiT models (SD3, …)."""
    # Reuse the HF ingestor path — SD3 is basically a transformer twin-track.
    from neuraldraft.ingestors.hf_config import _config_to_graph
    from types import SimpleNamespace

    cfg_ns = SimpleNamespace(**config)
    # Inject model_type so the HF ingestor picks the right template
    cfg_ns.model_type = "sd3"  # will fall back to "transformer" in _detect_template
    # Attach the template override so layouts can pick mmdit
    g = _config_to_graph(cfg_ns)
    # Override template in graph metadata
    first_node = next(iter(g.nodes), None)
    if first_node:
        first_node.meta["architecture_template"] = "mmdit"
    return g


def _build_video_diffusion_graph(config: dict, template: str, repo_id: str) -> LogicalGraph:
    """Build a lightweight video diffusion graph with temporal/spatial lanes."""
    g = _build_dit_graph(config, template, repo_id)
    first_node = next(iter(g.nodes), None)
    if first_node:
        first_node.meta["architecture_template"] = "video_diffusion"
        first_node.meta["modalities"] = [
            {"name": "Video Latents", "kind": "video"},
            {"name": "Text Conditioning", "kind": "text"},
        ]
    return g


def _build_unet_graph(config: dict, template: str, repo_id: str) -> LogicalGraph:
    """Lightweight stub for diffusers UNet2DConditionModel."""
    from neuraldraft.ingestors.hf_config import _config_to_graph
    from types import SimpleNamespace
    cfg_ns = SimpleNamespace(**config)
    cfg_ns.model_type = "unet_2d_condition"
    return _config_to_graph(cfg_ns)


def _build_vae_graph(config: dict, template: str, repo_id: str) -> LogicalGraph:
    """Lightweight stub for diffusers AutoencoderKL."""
    from neuraldraft.ingestors.hf_config import _config_to_graph
    from types import SimpleNamespace
    cfg_ns = SimpleNamespace(**config)
    cfg_ns.model_type = "vae"
    return _config_to_graph(cfg_ns)


_BUILDERS = {
    "dit":   _build_dit_graph,
    "mmdit": _build_mmdit_graph,
    "video_diffusion": _build_video_diffusion_graph,
    "unet":  _build_unet_graph,
    "vae":   _build_vae_graph,
}
