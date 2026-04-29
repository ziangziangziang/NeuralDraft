"""Canonical architecture metadata model and registry.

This module is the normalization layer between model configs and NeuralDraft's
legacy :class:`~neuraldraft.ingestors.graph.LogicalGraph` representation.
Ingestors should build an :class:`ArchitectureSpec` first, then derive graphs,
structure dictionaries, or visual templates from it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from neuraldraft.ingestors.graph import Edge, LogicalGraph, Node, NodeType


@dataclass
class BlockSpec:
    """A repeated architecture block group."""

    kind: str
    repeat: int = 1
    hidden_size: int = 768
    heads: int = 12
    kv_heads: int | None = None
    ffn_size: int | None = None
    param_count: int = 0
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RoutingSpec:
    """Sparse-routing metadata for MoE-style architectures."""

    num_experts: int | None = None
    top_k: int | None = None
    shared_experts: int = 0
    active_params: int = 0
    total_params: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AttentionSpec:
    """Attention and sequence-mixing feature flags."""

    gqa: bool = False
    mqa: bool = False
    mla: bool = False
    sliding_window: bool = False
    local: bool = False
    global_attention: bool = True
    cross_attention: bool = False
    rope_theta: float | None = None
    max_position_embeddings: int | None = None
    kv_cache_compression: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ModalitySpec:
    """One input/output modality lane."""

    name: str
    kind: str
    hidden_size: int | None = None
    tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ArchitectureSpec:
    """Canonical architecture description consumed throughout NeuralDraft."""

    model: str = ""
    model_type: str = "unknown"
    family: str = "decoder"
    template: str = "transformer"
    blocks: list[BlockSpec] = field(default_factory=list)
    routing: RoutingSpec = field(default_factory=RoutingSpec)
    attention: AttentionSpec = field(default_factory=AttentionSpec)
    modalities: list[ModalitySpec] = field(default_factory=list)
    vocab_size: int = 32000
    hidden_size: int = 768
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "model_type": self.model_type,
            "family": self.family,
            "template": self.template,
            "blocks": [b.to_dict() for b in self.blocks],
            "routing": self.routing.to_dict(),
            "attention": self.attention.to_dict(),
            "modalities": [m.to_dict() for m in self.modalities],
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ArchitectureRegistryEntry:
    """Static registry entry for a model family."""

    family: str
    template: str
    block_type: str
    has_moe: bool = False
    has_mla: bool = False
    modalities: tuple[str, ...] = ()


_REGISTRY: dict[str, ArchitectureRegistryEntry] = {
    # Dense decoder-only transformers
    "llama": ArchitectureRegistryEntry("decoder", "transformer", "transformer"),
    "mistral": ArchitectureRegistryEntry("decoder", "transformer", "transformer"),
    "gpt2": ArchitectureRegistryEntry("decoder", "transformer", "transformer"),
    "gpt_neo": ArchitectureRegistryEntry("decoder", "transformer", "transformer"),
    "gpt_neox": ArchitectureRegistryEntry("decoder", "transformer", "transformer"),
    "falcon": ArchitectureRegistryEntry("decoder", "transformer", "transformer"),
    "gemma": ArchitectureRegistryEntry("decoder", "transformer", "transformer"),
    "gemma2": ArchitectureRegistryEntry("decoder", "transformer", "transformer"),
    "phi": ArchitectureRegistryEntry("decoder", "transformer", "transformer"),
    "phi2": ArchitectureRegistryEntry("decoder", "transformer", "transformer"),
    "phi3": ArchitectureRegistryEntry("decoder", "transformer", "transformer"),
    "qwen2": ArchitectureRegistryEntry("decoder", "transformer", "transformer"),
    "qwen3": ArchitectureRegistryEntry("decoder", "transformer", "transformer"),
    "bert": ArchitectureRegistryEntry("decoder", "transformer", "transformer"),
    "roberta": ArchitectureRegistryEntry("decoder", "transformer", "transformer"),
    "deberta": ArchitectureRegistryEntry("decoder", "transformer", "transformer"),
    # MoE and MLA variants
    "mixtral": ArchitectureRegistryEntry("moe_decoder", "moe", "moe_transformer", True),
    "dbrx": ArchitectureRegistryEntry("moe_decoder", "moe", "moe_transformer", True),
    "qwen2_moe": ArchitectureRegistryEntry("moe_decoder", "moe", "moe_transformer", True),
    "qwen3_moe": ArchitectureRegistryEntry("moe_decoder", "moe", "moe_transformer", True),
    "qwen2moe": ArchitectureRegistryEntry("moe_decoder", "moe", "moe_transformer", True),
    "qwen3moe": ArchitectureRegistryEntry("moe_decoder", "moe", "moe_transformer", True),
    "deepseek_v2": ArchitectureRegistryEntry(
        "moe_decoder", "deepseek_v3", "moe_transformer", True, True,
    ),
    "deepseek_v3": ArchitectureRegistryEntry(
        "moe_decoder", "deepseek_v3", "moe_transformer", True, True,
    ),
    "deepseek2": ArchitectureRegistryEntry(
        "moe_decoder", "deepseek_v3", "moe_transformer", True, True,
    ),
    "deepseek2moe": ArchitectureRegistryEntry(
        "moe_decoder", "deepseek_v3", "moe_transformer", True, True,
    ),
    # Hybrid dense/sparse decoders
    "llama4": ArchitectureRegistryEntry("hybrid_moe", "hybrid_moe", "hybrid_moe", True),
    "llama4_moe": ArchitectureRegistryEntry("hybrid_moe", "hybrid_moe", "hybrid_moe", True),
    "qwen3_next": ArchitectureRegistryEntry("ssm_hybrid", "ssm_hybrid", "ssm_hybrid", True),
    # Encoder-decoder
    "t5": ArchitectureRegistryEntry("encoder_decoder", "encoder_decoder", "encoder_decoder"),
    "bart": ArchitectureRegistryEntry("encoder_decoder", "encoder_decoder", "encoder_decoder"),
    "mbart": ArchitectureRegistryEntry("encoder_decoder", "encoder_decoder", "encoder_decoder"),
    "mt5": ArchitectureRegistryEntry("encoder_decoder", "encoder_decoder", "encoder_decoder"),
    "longt5": ArchitectureRegistryEntry("encoder_decoder", "encoder_decoder", "encoder_decoder"),
    "pegasus": ArchitectureRegistryEntry("encoder_decoder", "encoder_decoder", "encoder_decoder"),
    # Diffusion / multimodal
    "dit": ArchitectureRegistryEntry("diffusion", "dit", "dual_attn"),
    "pixart": ArchitectureRegistryEntry("diffusion", "dit", "dual_attn"),
    "pixart_alpha": ArchitectureRegistryEntry("diffusion", "dit", "dual_attn"),
    "pixart_sigma": ArchitectureRegistryEntry("diffusion", "dit", "dual_attn"),
    "sd3_transformer_2d": ArchitectureRegistryEntry("diffusion", "mmdit", "dual_attn"),
    "flux_transformer_2d": ArchitectureRegistryEntry("diffusion", "mmdit", "dual_attn"),
    "unet": ArchitectureRegistryEntry("diffusion", "unet", "conv"),
    "unet_2d_condition": ArchitectureRegistryEntry("diffusion", "unet", "conv"),
    "vae": ArchitectureRegistryEntry("diffusion", "vae", "vae"),
    "autoencoder_kl": ArchitectureRegistryEntry("diffusion", "vae", "vae"),
    "qwen_vl": ArchitectureRegistryEntry(
        "multimodal", "qwen_vl", "vl_merge", modalities=("image", "text"),
    ),
    "qwen2_vl": ArchitectureRegistryEntry(
        "multimodal", "qwen_vl", "vl_merge", modalities=("image", "text"),
    ),
    "llava": ArchitectureRegistryEntry(
        "multimodal", "qwen_vl", "vl_merge", modalities=("image", "text"),
    ),
    "llava_next": ArchitectureRegistryEntry(
        "multimodal", "qwen_vl", "vl_merge", modalities=("image", "text"),
    ),
    "ltx_video": ArchitectureRegistryEntry(
        "video_diffusion", "video_diffusion", "dual_attn", modalities=("video", "text"),
    ),
    # SSM / sequence-mixer hybrids
    "mamba": ArchitectureRegistryEntry("ssm_hybrid", "ssm_hybrid", "ssm_hybrid"),
    "mamba2": ArchitectureRegistryEntry("ssm_hybrid", "ssm_hybrid", "ssm_hybrid"),
    "jamba": ArchitectureRegistryEntry("ssm_hybrid", "ssm_hybrid", "ssm_hybrid", True),
}


def _get(cfg: Any, name: str, default: Any = None) -> Any:
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _as_model_type(value: str | None) -> str:
    return (value or "unknown").lower().replace("-", "_")


def registry_entry_for_model_type(model_type: str) -> ArchitectureRegistryEntry:
    """Return the canonical registry entry for *model_type*."""
    normalized = _as_model_type(model_type)
    if normalized in _REGISTRY:
        return _REGISTRY[normalized]
    if "moe" in normalized or "expert" in normalized:
        return ArchitectureRegistryEntry("moe_decoder", "moe", "moe_transformer", True)
    if "mamba" in normalized or "deltanet" in normalized or "ssm" in normalized:
        return ArchitectureRegistryEntry("ssm_hybrid", "ssm_hybrid", "ssm_hybrid")
    return ArchitectureRegistryEntry("decoder", "transformer", "transformer")


def architecture_template_for_model_type(model_type: str) -> str:
    return registry_entry_for_model_type(model_type).template


def block_type_for_model_type(model_type: str) -> str:
    return registry_entry_for_model_type(model_type).block_type


def build_architecture(config: Any, repo_id: str = "") -> dict[str, Any]:
    """Build a serializable canonical architecture spec from a config object."""
    model_type = _as_model_type(_get(config, "model_type", "unknown"))
    entry = registry_entry_for_model_type(model_type)

    hidden = (
        _get(config, "hidden_size", None)
        or _get(config, "n_embd", None)
        or _get(config, "d_model", None)
        or _get(config, "inner_dim", None)
        or 768
    )
    layers = (
        _get(config, "num_hidden_layers", None)
        or _get(config, "n_layer", None)
        or _get(config, "num_layers", None)
        or _get(config, "depth", None)
        or 12
    )
    decoder_layers = _get(config, "num_decoder_layers", None) or _get(config, "decoder_layers", None)
    heads = (
        _get(config, "num_attention_heads", None)
        or _get(config, "n_head", None)
        or _get(config, "num_heads", None)
        or 12
    )
    kv_heads = _get(config, "num_key_value_heads", None) or heads
    ffn = _get(config, "intermediate_size", None) or _get(config, "d_ff", None) or hidden * 4
    vocab = _get(config, "vocab_size", 32000)
    head_dim = _get(config, "head_dim", None) or max(hidden // max(heads, 1), 1)
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    num_experts = _get(config, "num_local_experts", None) or _get(config, "num_experts", None)
    top_k = _get(config, "num_experts_per_tok", None) or _get(config, "expert_used_count", None)
    moe_ffn = _get(config, "moe_intermediate_size", None) or ffn
    shared_ffn = _get(config, "shared_expert_intermediate_size", None)
    shared_experts = int(bool(shared_ffn))

    if num_experts and entry.family == "decoder":
        entry = ArchitectureRegistryEntry("moe_decoder", "moe", "moe_transformer", True)
    if model_type.startswith("deepseek") and num_experts:
        entry = ArchitectureRegistryEntry("moe_decoder", "deepseek_v3", "moe_transformer", True, True)
    if _get(config, "is_encoder_decoder", False):
        entry = ArchitectureRegistryEntry("encoder_decoder", "encoder_decoder", "encoder_decoder")

    attn_params = (q_dim * hidden) + (2 * kv_dim * hidden) + (hidden * q_dim)
    dense_ffn_params = (2 * hidden * ffn) + (ffn * hidden)
    moe_expert_params = (2 * hidden * moe_ffn) + (moe_ffn * hidden)
    router_params = (num_experts or 0) * hidden
    shared_params = ((2 * hidden * shared_ffn) + (shared_ffn * hidden)) if shared_ffn else 0
    block_params = attn_params + (
        (num_experts * moe_expert_params) + router_params + shared_params
        if num_experts else dense_ffn_params
    )
    active_block_params = attn_params + (
        ((top_k or 1) * moe_expert_params) + router_params + shared_params
        if num_experts else dense_ffn_params
    )
    embed_params = vocab * hidden
    total_params = embed_params + (layers * block_params) + hidden + embed_params
    active_params = embed_params + (layers * active_block_params) + hidden + embed_params

    attention = AttentionSpec(
        gqa=bool(kv_heads and kv_heads < heads and kv_heads > 1),
        mqa=bool(kv_heads == 1 and heads > 1),
        mla=bool(entry.has_mla or _get(config, "kv_lora_rank", None) or _get(config, "q_lora_rank", None)),
        sliding_window=bool(_get(config, "sliding_window", None)),
        local=bool(_get(config, "use_sliding_window", False)),
        global_attention=True,
        cross_attention=entry.family == "encoder_decoder",
        rope_theta=_get(config, "rope_theta", None),
        max_position_embeddings=_get(config, "max_position_embeddings", None),
        kv_cache_compression="MLA latent KV" if entry.has_mla else None,
    )

    blocks: list[BlockSpec]
    if entry.family == "encoder_decoder":
        enc_layers = layers
        dec_layers = decoder_layers or layers
        blocks = [
            BlockSpec(
                kind="encoder_block", repeat=enc_layers, hidden_size=hidden,
                heads=heads, kv_heads=kv_heads, ffn_size=ffn,
                param_count=attn_params + dense_ffn_params, label="Encoder Block",
            ),
            BlockSpec(
                kind="decoder_cross_block", repeat=dec_layers, hidden_size=hidden,
                heads=heads, kv_heads=kv_heads, ffn_size=ffn,
                param_count=(2 * attn_params) + dense_ffn_params,
                label="Decoder Block",
            ),
        ]
    elif entry.family == "hybrid_moe":
        dense_layers = _get(config, "num_dense_layers", None) or max(layers // 4, 1)
        moe_layers = max(layers - dense_layers, 1)
        blocks = [
            BlockSpec(
                kind="dense_transformer_block", repeat=dense_layers, hidden_size=hidden,
                heads=heads, kv_heads=kv_heads, ffn_size=ffn,
                param_count=attn_params + dense_ffn_params, label="Dense Block",
            ),
            BlockSpec(
                kind="moe_transformer_block", repeat=moe_layers, hidden_size=hidden,
                heads=heads, kv_heads=kv_heads, ffn_size=moe_ffn,
                param_count=block_params, label="MoE Block",
            ),
        ]
    elif entry.family == "ssm_hybrid":
        ssm_layers = _get(config, "num_ssm_layers", None) or max(layers // 2, 1)
        attn_layers = max(layers - ssm_layers, 1)
        blocks = [
            BlockSpec(
                kind="ssm_mixer_block", repeat=ssm_layers, hidden_size=hidden,
                heads=heads, kv_heads=kv_heads, ffn_size=ffn,
                param_count=3 * hidden * hidden, label="SSM Mixer",
            ),
            BlockSpec(
                kind="attention_block", repeat=attn_layers, hidden_size=hidden,
                heads=heads, kv_heads=kv_heads, ffn_size=ffn,
                param_count=attn_params + dense_ffn_params, label="Attention Block",
            ),
        ]
    else:
        block_kind = "moe_transformer_block" if num_experts else "transformer_block"
        blocks = [
            BlockSpec(
                kind=block_kind, repeat=layers, hidden_size=hidden,
                heads=heads, kv_heads=kv_heads, ffn_size=moe_ffn if num_experts else ffn,
                param_count=block_params, label="MoE Transformer Block" if num_experts else "Transformer Block",
            )
        ]

    modalities = [ModalitySpec(name=m.title(), kind=m, hidden_size=hidden) for m in entry.modalities]
    if entry.family == "video_diffusion" and not modalities:
        modalities = [
            ModalitySpec("Video Latents", "video", hidden),
            ModalitySpec("Text Conditioning", "text", hidden),
        ]

    spec = ArchitectureSpec(
        model=repo_id,
        model_type=model_type,
        family=entry.family,
        template=entry.template,
        blocks=blocks,
        routing=RoutingSpec(
            num_experts=num_experts,
            top_k=top_k or (2 if num_experts else None),
            shared_experts=shared_experts,
            active_params=active_params,
            total_params=total_params,
        ),
        attention=attention,
        modalities=modalities,
        vocab_size=vocab,
        hidden_size=hidden,
        metadata={
            "num_hidden_layers": layers,
            "num_encoder_layers": layers if entry.family == "encoder_decoder" else None,
            "num_decoder_layers": decoder_layers or layers if entry.family == "encoder_decoder" else None,
            "intermediate_size": ffn,
            "moe_intermediate_size": moe_ffn if num_experts else None,
            "head_dim": head_dim,
        },
    )
    return spec.to_dict()


def spec_to_graph(spec: ArchitectureSpec | dict[str, Any]) -> LogicalGraph:
    """Convert an architecture spec to a backward-compatible LogicalGraph."""
    data = spec.to_dict() if isinstance(spec, ArchitectureSpec) else spec
    template = data.get("template", "transformer")
    family = data.get("family", "decoder")
    hidden = data.get("hidden_size", 768)
    vocab = data.get("vocab_size", 32000)
    routing = data.get("routing", {})
    attention = data.get("attention", {})

    g = LogicalGraph()
    g.add_node(Node(
        id="embedding",
        type=NodeType.EMBEDDING,
        label="Token Embedding",
        meta={
            "vocab_size": vocab,
            "hidden_size": hidden,
            "param_count": vocab * hidden,
            "architecture_template": template,
            "architecture_family": family,
            "model_type": data.get("model_type", "unknown"),
            "attention": attention,
            "routing": routing,
            "modalities": data.get("modalities", []),
        },
    ))

    prev = "embedding"
    blocks = data.get("blocks", [])
    for idx, block in enumerate(blocks):
        kind = block.get("kind", "transformer_block")
        node_id = "transformer_block" if len(blocks) == 1 else f"{kind}_{idx}"
        node_type = NodeType.ATTENTION
        if "ssm" in kind:
            node_type = NodeType.UNKNOWN
        label = block.get("label") or kind.replace("_", " ").title()
        meta = {
            "hidden_size": block.get("hidden_size", hidden),
            "num_heads": block.get("heads", 0),
            "num_kv_heads": block.get("kv_heads", block.get("heads", 0)),
            "intermediate_size": block.get("ffn_size", 0),
            "repeat": block.get("repeat", 1),
            "abbreviated": block.get("repeat", 1) > 1,
            "param_count": block.get("param_count", 0),
            "template": template,
            "architecture_template": template,
            "architecture_family": family,
            "block_kind": kind,
            "attention": attention,
            "routing": routing,
        }
        if routing.get("num_experts"):
            meta["num_experts"] = routing["num_experts"]
            meta["num_experts_per_tok"] = routing.get("top_k", 2)
            meta["num_shared_experts"] = routing.get("shared_experts", 0)
        g.add_node(Node(id=node_id, type=node_type, label=label, meta=meta))
        g.add_edge(Edge(src=prev, dst=node_id))
        prev = node_id

    g.add_node(Node(
        id="lm_head",
        type=NodeType.OUTPUT_HEAD,
        label="LM Head",
        meta={"hidden_size": hidden, "vocab_size": vocab, "param_count": vocab * hidden},
    ))
    g.add_edge(Edge(src=prev, dst="lm_head"))
    return g

