"""Architecture-aware structure dict builder.

Converts a ``transformers.AutoConfig`` (or raw dict) into a canonical
structure dict describing every weight module, its shape, and its position
in the forward-pass execution graph.

The structure dict is the single data exchange format consumed by
:class:`~neuraldraft.layout.block_design.BlockDesignLayout`.

Usage::

    from transformers import AutoConfig
    import neuraldraft as nd

    cfg = AutoConfig.from_pretrained("meta-llama/Llama-3.2-1B")
    structure = nd.build_structure(cfg, repo_id="meta-llama/Llama-3.2-1B")
    nd.Visualizer().draw_block_design(structure).save("llama.svg")
"""

from __future__ import annotations

from typing import Any

from neuraldraft.architecture import block_type_for_model_type
from neuraldraft.architecture import build_architecture as _build_architecture


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _w(shape: list[int]) -> dict:
    """Shorthand: ``{"shape": [dim, ...]}``."""
    return {"shape": shape}


def _prod(shape: list[int]) -> int:
    p = 1
    for s in shape:
        p *= s
    return p


def _module(
    path: str,
    *,
    exec_pos: int,
    module_type: str,
    weights: list[dict],
    repeat: int | None = None,
    submodules: list[dict] | None = None,
    notes: str | None = None,
) -> dict:
    entry: dict[str, Any] = {
        "exec_position": exec_pos,
        "path": path,
        "type": module_type,
        "weights": weights,
    }
    if repeat is not None:
        entry["repeat"] = repeat
    if submodules is not None:
        entry["submodules"] = submodules
    if notes:
        entry["notes"] = notes
    return entry


def _count_params(modules: list[dict]) -> int:
    total = 0
    for m in modules:
        rep = m.get("repeat", 1)
        for w in m.get("weights", []):
            total += rep * _prod(w["shape"])
        for sm in m.get("submodules", []):
            srep = sm.get("repeat", 1) * rep
            for w in sm.get("weights", []):
                total += srep * _prod(w["shape"])
    return total


def _count_active_params(modules: list[dict], num_experts_per_tok: int) -> int:
    total = 0
    for m in modules:
        rep = m.get("repeat", 1)
        for w in m.get("weights", []):
            total += rep * _prod(w["shape"])
        for sm in m.get("submodules", []):
            is_expert_pool = sm.get("type") == "moe_expert_ffn"
            if is_expert_pool:
                active_repeat = rep * num_experts_per_tok
            else:
                active_repeat = rep * sm.get("repeat", 1)
            for w in sm.get("weights", []):
                total += active_repeat * _prod(w["shape"])
    return total


# ---------------------------------------------------------------------------
# Architecture detection
# ---------------------------------------------------------------------------

# model_type → block_type mapping
_MODEL_TYPE_TO_BLOCK: dict[str, str] = {
    # Dense transformers
    "llama": "transformer",
    "mistral": "transformer",
    "gpt2": "transformer",
    "gpt_neox": "transformer",
    "falcon": "transformer",
    "gemma": "transformer",
    "gemma2": "transformer",
    "phi": "transformer",
    "phi3": "transformer",
    "starcoder2": "transformer",
    "internlm2": "transformer",
    "command": "transformer",
    "cohere": "transformer",
    # MoE transformers
    "qwen3_moe": "moe_transformer",
    "qwen2_moe": "moe_transformer",
    "mixtral": "moe_transformer",
    "dbrx": "moe_transformer",
    "deepseek_v2": "moe_transformer",
    "deepseek_v3": "moe_transformer",
    "arctic": "moe_transformer",
    "jamba": "moe_transformer",
    # Encoder-decoder / cross-attention
    "t5": "encoder_decoder",
    "bart": "encoder_decoder",
    "mbart": "encoder_decoder",
    "mt5": "encoder_decoder",
    "longt5": "encoder_decoder",
    "pegasus": "encoder_decoder",
    # Conv / UNet
    "unet": "conv",
    "unet_2d_condition": "conv",
    # VAE
    "vae": "vae",
    "autoencoder_kl": "vae",
    # Vision-language
    "qwen_vl": "vl_merge",
    "qwen2_vl": "vl_merge",
    "llava": "vl_merge",
    "llava_next": "vl_merge",
    # Dual-stream diffusion
    "mmdit": "dual_attn",
    "sd3_transformer_2d": "dual_attn",
    "flux_transformer_2d": "dual_attn",
}


def _detect_block_type(cfg) -> str:
    """Detect the block type from a config object or dict."""
    if isinstance(cfg, dict):
        model_type = cfg.get("model_type", "")
    else:
        model_type = getattr(cfg, "model_type", "")

    block_type = block_type_for_model_type(model_type)
    if block_type != "transformer" or model_type in _MODEL_TYPE_TO_BLOCK:
        return block_type

    # Heuristic from field presence
    if isinstance(cfg, dict):
        has_experts = cfg.get("num_local_experts") or cfg.get("num_experts")
        has_cross = cfg.get("is_encoder_decoder")
    else:
        has_experts = getattr(cfg, "num_local_experts", None) or getattr(cfg, "num_experts", None)
        has_cross = getattr(cfg, "is_encoder_decoder", False)

    if has_experts:
        return "moe_transformer"
    if has_cross:
        return "encoder_decoder"
    return "transformer"


def build_architecture(config, repo_id: str = "") -> dict:
    """Build the canonical architecture spec for *config*.

    This is the public serializable representation that new ingestors and
    renderers should use before deriving legacy graphs or structure dicts.
    """
    return _build_architecture(config, repo_id=repo_id)


# ---------------------------------------------------------------------------
# Architecture-specific builders
# ---------------------------------------------------------------------------

def _getattr_or_key(cfg, name: str, default=None):
    """Get attribute from config object or key from dict."""
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _build_transformer_structure(cfg, repo_id: str) -> dict:
    """Dense transformer (Llama, GPT, Mistral, etc.)."""
    H = _getattr_or_key(cfg, "hidden_size", 2048)
    L = _getattr_or_key(cfg, "num_hidden_layers", 28)
    V = _getattr_or_key(cfg, "vocab_size", 32000)
    Nh = _getattr_or_key(cfg, "num_attention_heads", 32)
    Nkv = _getattr_or_key(cfg, "num_key_value_heads", None) or Nh
    head_dim = _getattr_or_key(cfg, "head_dim", None) or (H // Nh)
    q_dim = Nh * head_dim
    kv_dim = Nkv * head_dim
    intermediate = _getattr_or_key(cfg, "intermediate_size", H * 4)
    attn_bias = bool(_getattr_or_key(cfg, "attention_bias", False))

    sp = 0
    subs: list[dict] = []

    subs.append({"subexec_position": sp, "name": "input_layernorm",
                 "path": "model.layers.{i}.input_layernorm",
                 "type": "rms_norm",
                 "weights": [{"name": "weight", **_w([H])}]}); sp += 1

    q_weights = [{"name": "weight", **_w([q_dim, H])}]
    if attn_bias:
        q_weights.append({"name": "bias", **_w([q_dim])})
    subs.append({"subexec_position": sp, "name": "self_attn.q_proj",
                 "path": "model.layers.{i}.self_attn.q_proj",
                 "type": "linear", "weights": q_weights,
                 "notes": f"Q heads={Nh}, head_dim={head_dim}"}); sp += 1

    k_weights = [{"name": "weight", **_w([kv_dim, H])}]
    if attn_bias:
        k_weights.append({"name": "bias", **_w([kv_dim])})
    subs.append({"subexec_position": sp, "name": "self_attn.k_proj",
                 "path": "model.layers.{i}.self_attn.k_proj",
                 "type": "linear", "weights": k_weights,
                 "notes": f"KV heads={Nkv} (GQA ratio={Nh // Nkv})"}); sp += 1

    v_weights = [{"name": "weight", **_w([kv_dim, H])}]
    if attn_bias:
        v_weights.append({"name": "bias", **_w([kv_dim])})
    subs.append({"subexec_position": sp, "name": "self_attn.v_proj",
                 "path": "model.layers.{i}.self_attn.v_proj",
                 "type": "linear", "weights": v_weights}); sp += 1

    subs.append({"subexec_position": sp, "name": "self_attn.o_proj",
                 "path": "model.layers.{i}.self_attn.o_proj",
                 "type": "linear",
                 "weights": [{"name": "weight", **_w([H, q_dim])}]}); sp += 1

    subs.append({"subexec_position": sp, "name": "residual_add_1",
                 "path": "model.layers.{i}", "type": "elementwise_add",
                 "weights": [], "notes": "x = x + attn_output"}); sp += 1

    subs.append({"subexec_position": sp, "name": "post_attention_layernorm",
                 "path": "model.layers.{i}.post_attention_layernorm",
                 "type": "rms_norm",
                 "weights": [{"name": "weight", **_w([H])}]}); sp += 1

    # SwiGLU FFN: gate + up → down
    subs.append({"subexec_position": sp, "name": "mlp.gate_proj",
                 "path": "model.layers.{i}.mlp.gate_proj",
                 "type": "linear",
                 "weights": [{"name": "weight", **_w([intermediate, H])}]}); sp += 1
    subs.append({"subexec_position": sp, "name": "mlp.up_proj",
                 "path": "model.layers.{i}.mlp.up_proj",
                 "type": "linear",
                 "weights": [{"name": "weight", **_w([intermediate, H])}]}); sp += 1
    subs.append({"subexec_position": sp, "name": "mlp.down_proj",
                 "path": "model.layers.{i}.mlp.down_proj",
                 "type": "linear",
                 "weights": [{"name": "weight", **_w([H, intermediate])}]}); sp += 1

    subs.append({"subexec_position": sp, "name": "residual_add_2",
                 "path": "model.layers.{i}", "type": "elementwise_add",
                 "weights": [], "notes": "x = x + mlp_output"})

    exec_graph = _build_standard_exec_graph(
        V, H, L, subs, is_moe=False, repo_id=repo_id,
    )

    total_params = _count_params(exec_graph)
    return _assemble_structure(
        repo_id, cfg, exec_graph,
        block_type="transformer",
        is_moe=False,
        total_params=total_params,
        active_params=total_params,
    )


def _build_moe_transformer_structure(cfg, repo_id: str) -> dict:
    """MoE transformer (Qwen MoE, Mixtral, DeepSeek, etc.)."""
    H = _getattr_or_key(cfg, "hidden_size", 2048)
    L = _getattr_or_key(cfg, "num_hidden_layers", 28)
    V = _getattr_or_key(cfg, "vocab_size", 151936)
    Nh = _getattr_or_key(cfg, "num_attention_heads", 32)
    Nkv = _getattr_or_key(cfg, "num_key_value_heads", None) or Nh
    head_dim = _getattr_or_key(cfg, "head_dim", None) or (H // Nh)
    q_dim = Nh * head_dim
    kv_dim = Nkv * head_dim
    attn_bias = bool(_getattr_or_key(cfg, "attention_bias", False))

    num_experts = (_getattr_or_key(cfg, "num_local_experts", None)
                   or _getattr_or_key(cfg, "num_experts", None) or 8)
    num_experts_per_tok = _getattr_or_key(cfg, "num_experts_per_tok", 2)
    moe_ffn = (_getattr_or_key(cfg, "moe_intermediate_size", None)
               or _getattr_or_key(cfg, "intermediate_size", H * 4))
    shared_ffn = _getattr_or_key(cfg, "shared_expert_intermediate_size", None)
    has_shared = shared_ffn is not None

    sp = 0
    subs: list[dict] = []

    subs.append({"subexec_position": sp, "name": "input_layernorm",
                 "path": "model.layers.{i}.input_layernorm",
                 "type": "rms_norm",
                 "weights": [{"name": "weight", **_w([H])}]}); sp += 1

    q_weights = [{"name": "weight", **_w([q_dim, H])}]
    if attn_bias:
        q_weights.append({"name": "bias", **_w([q_dim])})
    subs.append({"subexec_position": sp, "name": "self_attn.q_proj",
                 "path": "model.layers.{i}.self_attn.q_proj",
                 "type": "linear", "weights": q_weights,
                 "notes": f"Q heads={Nh}, head_dim={head_dim}"}); sp += 1

    k_weights = [{"name": "weight", **_w([kv_dim, H])}]
    if attn_bias:
        k_weights.append({"name": "bias", **_w([kv_dim])})
    subs.append({"subexec_position": sp, "name": "self_attn.k_proj",
                 "path": "model.layers.{i}.self_attn.k_proj",
                 "type": "linear", "weights": k_weights,
                 "notes": f"KV heads={Nkv} (GQA ratio={Nh // Nkv})"}); sp += 1

    v_weights = [{"name": "weight", **_w([kv_dim, H])}]
    if attn_bias:
        v_weights.append({"name": "bias", **_w([kv_dim])})
    subs.append({"subexec_position": sp, "name": "self_attn.v_proj",
                 "path": "model.layers.{i}.self_attn.v_proj",
                 "type": "linear", "weights": v_weights}); sp += 1

    subs.append({"subexec_position": sp, "name": "self_attn.o_proj",
                 "path": "model.layers.{i}.self_attn.o_proj",
                 "type": "linear",
                 "weights": [{"name": "weight", **_w([H, q_dim])}]}); sp += 1

    subs.append({"subexec_position": sp, "name": "residual_add_1",
                 "path": "model.layers.{i}", "type": "elementwise_add",
                 "weights": [], "notes": "x = x + attn_output"}); sp += 1

    subs.append({"subexec_position": sp, "name": "post_attention_layernorm",
                 "path": "model.layers.{i}.post_attention_layernorm",
                 "type": "rms_norm",
                 "weights": [{"name": "weight", **_w([H])}]}); sp += 1

    # MoE router
    subs.append({"subexec_position": sp, "name": "mlp.gate",
                 "path": "model.layers.{i}.mlp.gate",
                 "type": "linear_no_bias",
                 "weights": [{"name": "weight", **_w([num_experts, H])}],
                 "notes": f"Routes to top-{num_experts_per_tok} of {num_experts} experts"}); sp += 1

    # Expert FFN blocks
    subs.append({"subexec_position": sp, "name": "mlp.experts[k]",
                 "path": "model.layers.{i}.mlp.experts.{k}",
                 "type": "moe_expert_ffn", "repeat": num_experts,
                 "weights": [
                     {"name": "gate_proj.weight", **_w([moe_ffn, H])},
                     {"name": "up_proj.weight",   **_w([moe_ffn, H])},
                     {"name": "down_proj.weight", **_w([H, moe_ffn])},
                 ],
                 "notes": f"SwiGLU; only top-{num_experts_per_tok} are active per token"}); sp += 1

    if has_shared:
        subs.append({"subexec_position": sp, "name": "mlp.shared_expert",
                     "path": "model.layers.{i}.mlp.shared_expert",
                     "type": "shared_expert_ffn",
                     "weights": [
                         {"name": "gate_proj.weight", **_w([shared_ffn, H])},
                         {"name": "up_proj.weight",   **_w([shared_ffn, H])},
                         {"name": "down_proj.weight", **_w([H, shared_ffn])},
                     ],
                     "notes": "Always-active shared expert"}); sp += 1

    subs.append({"subexec_position": sp, "name": "mlp.expert_aggregate",
                 "path": "model.layers.{i}.mlp", "type": "weighted_sum",
                 "weights": [],
                 "notes": "Softmax-weighted sum of active expert outputs"}); sp += 1

    subs.append({"subexec_position": sp, "name": "residual_add_2",
                 "path": "model.layers.{i}", "type": "elementwise_add",
                 "weights": [], "notes": "x = x + mlp_output"})

    exec_graph = _build_standard_exec_graph(
        V, H, L, subs, is_moe=True, repo_id=repo_id,
        moe_notes=f"MoE: {num_experts} experts, top-{num_experts_per_tok} active"
                  + (", +1 shared expert" if has_shared else ""),
    )

    total_params = _count_params(exec_graph)
    active_params = _count_active_params(exec_graph, num_experts_per_tok)

    return _assemble_structure(
        repo_id, cfg, exec_graph,
        block_type="moe_transformer",
        is_moe=True,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        moe_intermediate_size=moe_ffn,
        shared_expert=has_shared,
        shared_expert_intermediate_size=shared_ffn,
        total_params=total_params,
        active_params=active_params,
    )


def _build_conv_structure(cfg, repo_id: str) -> dict:
    """Conv-based block (UNet residual block, diffusion)."""
    in_ch = _getattr_or_key(cfg, "in_channels", 4)
    out_ch = _getattr_or_key(cfg, "out_channels", 4)
    hidden = _getattr_or_key(cfg, "block_out_channels", [320, 640, 1280])
    if isinstance(hidden, (list, tuple)):
        hidden = hidden[0] if hidden else 320
    layers_per_block = _getattr_or_key(cfg, "layers_per_block", 2)

    sp = 0
    subs: list[dict] = []

    subs.append({"subexec_position": sp, "name": "norm1",
                 "path": "block.norm1", "type": "group_norm",
                 "weights": [{"name": "weight", **_w([hidden])},
                             {"name": "bias", **_w([hidden])}]}); sp += 1

    subs.append({"subexec_position": sp, "name": "conv1",
                 "path": "block.conv1", "type": "conv2d",
                 "weights": [{"name": "weight", **_w([hidden, hidden, 3, 3])}],
                 "notes": f"{hidden}→{hidden}, 3×3"}); sp += 1

    subs.append({"subexec_position": sp, "name": "activation",
                 "path": "block.act", "type": "silu",
                 "weights": []}); sp += 1

    subs.append({"subexec_position": sp, "name": "norm2",
                 "path": "block.norm2", "type": "group_norm",
                 "weights": [{"name": "weight", **_w([hidden])},
                             {"name": "bias", **_w([hidden])}]}); sp += 1

    subs.append({"subexec_position": sp, "name": "conv2",
                 "path": "block.conv2", "type": "conv2d",
                 "weights": [{"name": "weight", **_w([hidden, hidden, 3, 3])}],
                 "notes": f"{hidden}→{hidden}, 3×3"}); sp += 1

    subs.append({"subexec_position": sp, "name": "residual_add",
                 "path": "block", "type": "elementwise_add",
                 "weights": [], "notes": "x = x + conv_output"})

    exec_graph: list[dict] = []
    pos = 0
    exec_graph.append(_module(
        "encoder.conv_in", exec_pos=pos, module_type="conv2d",
        weights=[{"name": "weight", **_w([hidden, in_ch, 3, 3])}],
        notes=f"Input conv: {in_ch}→{hidden}",
    )); pos += 1

    exec_graph.append(_module(
        "encoder.block.{i}", exec_pos=pos,
        module_type="conv_block",
        weights=[], repeat=layers_per_block,
        submodules=subs,
        notes=f"ResNet block with GroupNorm + SiLU",
    )); pos += 1

    exec_graph.append(_module(
        "decoder.conv_out", exec_pos=pos, module_type="conv2d",
        weights=[{"name": "weight", **_w([out_ch, hidden, 3, 3])}],
        notes=f"Output conv: {hidden}→{out_ch}",
    ))

    total_params = _count_params(exec_graph)
    return {
        "model": repo_id,
        "architecture": {
            "model_type": _getattr_or_key(cfg, "model_type", "conv"),
            "block_type": "conv",
            "num_blocks": layers_per_block,
            "hidden_size": hidden,
            "in_channels": in_ch,
            "out_channels": out_ch,
            "is_moe": False,
            "estimated_total_params": total_params,
            "estimated_active_params_per_token": total_params,
        },
        "execution_graph": exec_graph,
    }


def _build_encoder_decoder_structure(cfg, repo_id: str) -> dict:
    """Encoder-decoder with cross-attention (T5, BART)."""
    H = _getattr_or_key(cfg, "d_model", None) or _getattr_or_key(cfg, "hidden_size", 768)
    L_enc = _getattr_or_key(cfg, "num_layers", None) or _getattr_or_key(cfg, "encoder_layers", 6)
    L_dec = _getattr_or_key(cfg, "num_decoder_layers", None) or L_enc
    V = _getattr_or_key(cfg, "vocab_size", 32128)
    Nh = _getattr_or_key(cfg, "num_heads", None) or _getattr_or_key(cfg, "num_attention_heads", 8)
    intermediate = _getattr_or_key(cfg, "d_ff", None) or _getattr_or_key(cfg, "intermediate_size", H * 4)
    head_dim = H // Nh

    # Encoder block submodules
    sp = 0
    enc_subs: list[dict] = []
    enc_subs.append({"subexec_position": sp, "name": "layer_norm",
                     "type": "layer_norm",
                     "weights": [{"name": "weight", **_w([H])}]}); sp += 1
    enc_subs.append({"subexec_position": sp, "name": "self_attn.q_proj",
                     "type": "linear",
                     "weights": [{"name": "weight", **_w([H, H])}]}); sp += 1
    enc_subs.append({"subexec_position": sp, "name": "self_attn.k_proj",
                     "type": "linear",
                     "weights": [{"name": "weight", **_w([H, H])}]}); sp += 1
    enc_subs.append({"subexec_position": sp, "name": "self_attn.v_proj",
                     "type": "linear",
                     "weights": [{"name": "weight", **_w([H, H])}]}); sp += 1
    enc_subs.append({"subexec_position": sp, "name": "self_attn.o_proj",
                     "type": "linear",
                     "weights": [{"name": "weight", **_w([H, H])}]}); sp += 1
    enc_subs.append({"subexec_position": sp, "name": "residual_add_1",
                     "type": "elementwise_add", "weights": []}); sp += 1
    enc_subs.append({"subexec_position": sp, "name": "ffn_layer_norm",
                     "type": "layer_norm",
                     "weights": [{"name": "weight", **_w([H])}]}); sp += 1
    enc_subs.append({"subexec_position": sp, "name": "ffn.wi",
                     "type": "linear",
                     "weights": [{"name": "weight", **_w([intermediate, H])}]}); sp += 1
    enc_subs.append({"subexec_position": sp, "name": "ffn.wo",
                     "type": "linear",
                     "weights": [{"name": "weight", **_w([H, intermediate])}]}); sp += 1
    enc_subs.append({"subexec_position": sp, "name": "residual_add_2",
                     "type": "elementwise_add", "weights": []})

    # Decoder block submodules (self-attn + cross-attn + FFN)
    sp = 0
    dec_subs: list[dict] = []
    dec_subs.append({"subexec_position": sp, "name": "input_layernorm",
                     "type": "layer_norm",
                     "weights": [{"name": "weight", **_w([H])}]}); sp += 1
    dec_subs.append({"subexec_position": sp, "name": "self_attn.q_proj",
                     "type": "linear",
                     "weights": [{"name": "weight", **_w([H, H])}]}); sp += 1
    dec_subs.append({"subexec_position": sp, "name": "self_attn.k_proj",
                     "type": "linear",
                     "weights": [{"name": "weight", **_w([H, H])}]}); sp += 1
    dec_subs.append({"subexec_position": sp, "name": "self_attn.v_proj",
                     "type": "linear",
                     "weights": [{"name": "weight", **_w([H, H])}]}); sp += 1
    dec_subs.append({"subexec_position": sp, "name": "self_attn.o_proj",
                     "type": "linear",
                     "weights": [{"name": "weight", **_w([H, H])}]}); sp += 1
    dec_subs.append({"subexec_position": sp, "name": "residual_add_1",
                     "type": "elementwise_add", "weights": []}); sp += 1
    # Cross-attention
    dec_subs.append({"subexec_position": sp, "name": "cross_attn_layer_norm",
                     "type": "layer_norm",
                     "weights": [{"name": "weight", **_w([H])}]}); sp += 1
    dec_subs.append({"subexec_position": sp, "name": "cross_attn.q_proj",
                     "type": "linear",
                     "weights": [{"name": "weight", **_w([H, H])}]}); sp += 1
    dec_subs.append({"subexec_position": sp, "name": "cross_attn.k_proj",
                     "type": "linear",
                     "weights": [{"name": "weight", **_w([H, H])}]}); sp += 1
    dec_subs.append({"subexec_position": sp, "name": "cross_attn.v_proj",
                     "type": "linear",
                     "weights": [{"name": "weight", **_w([H, H])}]}); sp += 1
    dec_subs.append({"subexec_position": sp, "name": "cross_attn.o_proj",
                     "type": "linear",
                     "weights": [{"name": "weight", **_w([H, H])}]}); sp += 1
    dec_subs.append({"subexec_position": sp, "name": "residual_add_cross",
                     "type": "elementwise_add", "weights": []}); sp += 1
    # FFN
    dec_subs.append({"subexec_position": sp, "name": "post_attention_layernorm",
                     "type": "layer_norm",
                     "weights": [{"name": "weight", **_w([H])}]}); sp += 1
    dec_subs.append({"subexec_position": sp, "name": "ffn.wi",
                     "type": "linear",
                     "weights": [{"name": "weight", **_w([intermediate, H])}]}); sp += 1
    dec_subs.append({"subexec_position": sp, "name": "ffn.wo",
                     "type": "linear",
                     "weights": [{"name": "weight", **_w([H, intermediate])}]}); sp += 1
    dec_subs.append({"subexec_position": sp, "name": "residual_add_2",
                     "type": "elementwise_add", "weights": []})

    exec_graph: list[dict] = []
    pos = 0
    exec_graph.append(_module(
        "encoder.embed_tokens", exec_pos=pos, module_type="embedding",
        weights=[{"name": "weight", **_w([V, H])}],
    )); pos += 1
    exec_graph.append(_module(
        "encoder.block.{i}", exec_pos=pos,
        module_type="transformer_block",
        weights=[], repeat=L_enc, submodules=enc_subs,
        notes=f"Encoder: {L_enc} layers",
    )); pos += 1
    exec_graph.append(_module(
        "decoder.embed_tokens", exec_pos=pos, module_type="embedding",
        weights=[{"name": "weight", **_w([V, H])}],
    )); pos += 1
    exec_graph.append(_module(
        "decoder.block.{i}", exec_pos=pos,
        module_type="cross_attn_transformer_block",
        weights=[], repeat=L_dec, submodules=dec_subs,
        notes=f"Decoder: {L_dec} layers with cross-attention",
    )); pos += 1
    exec_graph.append(_module(
        "lm_head", exec_pos=pos, module_type="linear",
        weights=[{"name": "weight", **_w([V, H])}],
    ))

    total_params = _count_params(exec_graph)
    return {
        "model": repo_id,
        "architecture": {
            "model_type": _getattr_or_key(cfg, "model_type", "t5"),
            "block_type": "encoder_decoder",
            "num_blocks": L_enc + L_dec,
            "num_encoder_layers": L_enc,
            "num_decoder_layers": L_dec,
            "hidden_size": H,
            "num_attention_heads": Nh,
            "head_dim": head_dim,
            "vocab_size": V,
            "is_moe": False,
            "estimated_total_params": total_params,
            "estimated_active_params_per_token": total_params,
        },
        "execution_graph": exec_graph,
    }


# ---------------------------------------------------------------------------
# Shared assembly helpers
# ---------------------------------------------------------------------------

def _build_standard_exec_graph(
    V: int, H: int, L: int, subs: list[dict],
    is_moe: bool, repo_id: str,
    moe_notes: str = "",
) -> list[dict]:
    """Build the standard embed → block(×L) → norm → lm_head execution graph."""
    exec_graph: list[dict] = []
    pos = 0
    exec_graph.append(_module(
        "model.embed_tokens", exec_pos=pos, module_type="embedding",
        weights=[{"name": "weight", **_w([V, H])}],
        notes=f"vocab_size={V}",
    )); pos += 1
    exec_graph.append(_module(
        "model.layers.{i}", exec_pos=pos,
        module_type="moe_transformer_block" if is_moe else "transformer_block",
        weights=[], repeat=L, submodules=subs,
        notes=moe_notes if is_moe else "Dense FFN",
    )); pos += 1
    exec_graph.append(_module(
        "model.norm", exec_pos=pos, module_type="rms_norm",
        weights=[{"name": "weight", **_w([H])}],
        notes="Final output norm before LM head",
    )); pos += 1
    exec_graph.append(_module(
        "lm_head", exec_pos=pos, module_type="linear_no_bias",
        weights=[{"name": "weight", **_w([V, H])}],
        notes="Unembedding projection to vocabulary logits",
    ))
    return exec_graph


def _assemble_structure(
    repo_id: str,
    cfg,
    exec_graph: list[dict],
    block_type: str,
    is_moe: bool,
    total_params: int,
    active_params: int,
    num_experts: int | None = None,
    num_experts_per_tok: int = 0,
    moe_intermediate_size: int | None = None,
    shared_expert: bool = False,
    shared_expert_intermediate_size: int | None = None,
) -> dict:
    """Assemble the final structure dict with architecture summary."""
    H = _getattr_or_key(cfg, "hidden_size", 2048)
    L = _getattr_or_key(cfg, "num_hidden_layers", 28)
    V = _getattr_or_key(cfg, "vocab_size", 32000)
    Nh = _getattr_or_key(cfg, "num_attention_heads", 32)
    Nkv = _getattr_or_key(cfg, "num_key_value_heads", None) or Nh
    head_dim = _getattr_or_key(cfg, "head_dim", None) or (H // Nh)

    return {
        "model": repo_id,
        "architecture": {
            "model_type": _getattr_or_key(cfg, "model_type", "unknown"),
            "block_type": block_type,
            "num_hidden_layers": L,
            "hidden_size": H,
            "num_attention_heads": Nh,
            "num_key_value_heads": Nkv,
            "head_dim": head_dim,
            "gqa_ratio": Nh // Nkv if Nkv else 1,
            "vocab_size": V,
            "is_moe": is_moe,
            "num_experts": num_experts,
            "num_experts_per_tok": num_experts_per_tok,
            "moe_intermediate_size": moe_intermediate_size,
            "shared_expert": shared_expert,
            "shared_expert_intermediate_size": shared_expert_intermediate_size,
            "rope_theta": _getattr_or_key(cfg, "rope_theta", None),
            "max_position_embeddings": _getattr_or_key(cfg, "max_position_embeddings", None),
            "estimated_total_params": total_params,
            "estimated_active_params_per_token": active_params,
        },
        "execution_graph": exec_graph,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_BLOCK_TYPE_BUILDERS: dict[str, Any] = {
    "transformer": _build_transformer_structure,
    "moe_transformer": _build_moe_transformer_structure,
    "conv": _build_conv_structure,
    "encoder_decoder": _build_encoder_decoder_structure,
}


def build_structure(config, repo_id: str = "") -> dict:
    """Build a canonical structure dict from a config object or dict.

    Args:
        config: A ``transformers.AutoConfig`` instance, or a plain dict with
                at minimum a ``"model_type"`` key.
        repo_id: Optional model identifier (e.g. ``"meta-llama/Llama-3.2-1B"``).

    Returns:
        A structure dict consumable by
        :meth:`~neuraldraft.layout.block_design.BlockDesignLayout.layout`.

    Examples::

        from transformers import AutoConfig
        import neuraldraft as nd

        cfg = AutoConfig.from_pretrained("meta-llama/Llama-3.2-1B")
        structure = nd.build_structure(cfg, "meta-llama/Llama-3.2-1B")
    """
    block_type = _detect_block_type(config)
    builder = _BLOCK_TYPE_BUILDERS.get(block_type, _build_transformer_structure)
    return builder(config, repo_id)
