"""End-to-end integration tests — real network, no mocking.

Passing criteria
----------------
1. **No full-weight download**: models are ingested from metadata only.
   - HF model   : ``config.json`` (<10 KB) via ``AutoConfig.from_pretrained``.
   - GGUF model : HTTP Range request; the adaptive probe must fetch
     **less than 10 % of the full GGUF file size**.
2. **All three output formats**: SVG, PNG, and PDF must be valid files.
3. **Sub-module close-plots**: a micro exploded view is rendered for every
   node in the logical graph (saved as individual SVGs).

Prerequisites
-------------
::

    pip install "neuraldraft[hf,gguf]"

Running
-------
::

    pytest tests/integration/ -m integration -v
    pytest tests/integration/ -m integration -v --tb=short

Output artefacts land in ``tests/integration/output/`` (git-ignored).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

import neuraldraft as nd
import neuraldraft.ingestors.gguf as _gguf_mod
from neuraldraft.ingestors.graph import NodeType

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# HuggingFace transformer model — MoE (35B total / 3B active)
QWEN_REPO = "Qwen/Qwen3-30B-A3B"          # primary — adjust if repo name differs

# GGUF repo on HuggingFace (unsloth quantisation of LTX-Video 2.3)
GGUF_REPO = "unsloth/LTX-2.3-GGUF"

OUTPUT_DIR = Path(__file__).parent / "output"


# ---------------------------------------------------------------------------
# Session-scoped output directory
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session", autouse=True)
def _output_dir() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _assert_valid_svg(path: Path) -> None:
    assert path.exists(), f"SVG not created: {path}"
    text = path.read_text(encoding="utf-8", errors="replace")
    assert "<svg" in text, f"Missing <svg tag in: {path}"


def _assert_valid_pdf(path: Path) -> None:
    assert path.exists(), f"PDF not created: {path}"
    with path.open("rb") as fh:
        assert fh.read(4) == b"%PDF", f"Missing %PDF header in: {path}"


def _assert_valid_png(path: Path) -> None:
    assert path.exists(), f"PNG not created: {path}"
    PNG_SIG = b"\x89PNG\r\n\x1a\n"
    with path.open("rb") as fh:
        assert fh.read(8) == PNG_SIG, f"Missing PNG signature in: {path}"


# ---------------------------------------------------------------------------
# Render helpers
# ---------------------------------------------------------------------------

def _render_all_formats(graph, prefix: str) -> dict[str, Path]:
    """Render the macro architecture view in SVG, PNG, and PDF.

    Returns a ``{ext: Path}`` dict so callers can assert on each file.
    """
    paths: dict[str, Path] = {}
    for ext in ("svg", "png", "pdf"):
        path = OUTPUT_DIR / f"{prefix}_macro.{ext}"
        nd.Visualizer(canvas_width=1400, canvas_height=900).draw_macro(graph).save(str(path))
        paths[ext] = path
    return paths


def _render_submodule_close_plots(graph, prefix: str) -> list[Path]:
    """Render a micro (exploded) close-plot for every node in the graph.

    Returns the list of generated SVG paths.
    Each file is named ``{prefix}_micro_{node_id}.svg``.
    """
    paths: list[Path] = []
    for node in graph.nodes:
        safe_id = node.id.replace("/", "_").replace(".", "_")
        path = OUTPUT_DIR / f"{prefix}_micro_{safe_id}.svg"
        nd.Visualizer(canvas_width=1000, canvas_height=700).draw_micro(
            graph, node_id=node.id
        ).save(str(path))
        paths.append(path)
    return paths


# ===========================================================================
# Part 1 — Qwen/Qwen3-30B-A3B  (HuggingFace config, no weight download)
# ===========================================================================

@pytest.fixture(scope="module")
def qwen_graph():
    """Load the Qwen3 MoE model structure.  Only config.json is fetched."""
    return nd.from_huggingface(QWEN_REPO)


@pytest.fixture(scope="module")
def qwen_config():
    """Return the raw ``AutoConfig`` for Qwen3-30B-A3B.

    Re-uses the locally cached ``config.json`` — no extra network round-trip
    after ``qwen_graph`` has already triggered the download.
    """
    try:
        from transformers import AutoConfig
    except ImportError:
        pytest.skip("transformers not installed")
    return AutoConfig.from_pretrained(QWEN_REPO)


# ---------------------------------------------------------------------------
# Structure JSON builder
# ---------------------------------------------------------------------------

def _build_structure_json(repo_id: str, cfg) -> dict[str, Any]:
    """Build a detailed model-structure dict from a transformers AutoConfig.

    The returned dict describes every weight module in the model, its inferred
    shape, and its position in the forward-pass execution graph.  Repeated
    blocks (transformer layers) are represented once with a ``"repeat"`` key
    so the file stays human-readable regardless of layer count.

    Shape conventions
    -----------------
    Linear weights follow PyTorch convention ``[out_features, in_features]``.
    Norm weights are ``[hidden_size]``.
    Embedding weights are ``[vocab_size, hidden_size]``.
    """
    H  = getattr(cfg, "hidden_size", 2048)
    L  = getattr(cfg, "num_hidden_layers", 28)
    V  = getattr(cfg, "vocab_size", 151936)
    Nh = getattr(cfg, "num_attention_heads", 32)
    Nkv = getattr(cfg, "num_key_value_heads", None) or Nh
    # Some configs expose head_dim explicitly (Qwen3 does)
    head_dim = getattr(cfg, "head_dim", None) or (H // Nh)
    q_dim   = Nh  * head_dim
    kv_dim  = Nkv * head_dim

    # MoE ffn dimensions — Qwen uses "moe_intermediate_size" for expert FFN
    num_experts        = getattr(cfg, "num_local_experts", None) or getattr(cfg, "num_experts", None)
    num_experts_per_tok = getattr(cfg, "num_experts_per_tok", 2)
    moe_ffn  = getattr(cfg, "moe_intermediate_size", None) or getattr(cfg, "intermediate_size", H * 4)
    # Shared expert (Qwen MoE-specific) — may not exist on all models
    shared_ffn = getattr(cfg, "shared_expert_intermediate_size", None)
    has_shared_expert = shared_ffn is not None
    is_moe = num_experts is not None and num_experts > 1

    # Attention bias (Qwen3 does NOT use bias in attn projections)
    attn_bias = bool(getattr(cfg, "attention_bias", False))

    def _w(shape: list[int]) -> dict:
        return {"shape": shape}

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

    # ------------------------------------------------------------------
    # Build the per-block submodule list (one canonical representative)
    # ------------------------------------------------------------------

    block_submodules: list[dict] = []
    sp = 0  # sub-position counter

    # 1. Input LayerNorm
    block_submodules.append({
        "subexec_position": sp, "name": "input_layernorm",
        "path": "model.layers.{i}.input_layernorm",
        "type": "rms_norm",
        "weights": [{"name": "weight", **_w([H])}],
    }); sp += 1

    # 2. Self-Attention Q projection
    q_weights = [{"name": "weight", **_w([q_dim, H])}]
    if attn_bias:
        q_weights.append({"name": "bias", **_w([q_dim])})
    block_submodules.append({
        "subexec_position": sp, "name": "self_attn.q_proj",
        "path": "model.layers.{i}.self_attn.q_proj",
        "type": "linear",
        "weights": q_weights,
        "notes": f"Q heads={Nh}, head_dim={head_dim}",
    }); sp += 1

    # 3. Self-Attention K projection
    k_weights = [{"name": "weight", **_w([kv_dim, H])}]
    if attn_bias:
        k_weights.append({"name": "bias", **_w([kv_dim])})
    block_submodules.append({
        "subexec_position": sp, "name": "self_attn.k_proj",
        "path": "model.layers.{i}.self_attn.k_proj",
        "type": "linear",
        "weights": k_weights,
        "notes": f"KV heads={Nkv} (GQA ratio={Nh // Nkv})",
    }); sp += 1

    # 4. Self-Attention V projection
    v_weights = [{"name": "weight", **_w([kv_dim, H])}]
    if attn_bias:
        v_weights.append({"name": "bias", **_w([kv_dim])})
    block_submodules.append({
        "subexec_position": sp, "name": "self_attn.v_proj",
        "path": "model.layers.{i}.self_attn.v_proj",
        "type": "linear",
        "weights": v_weights,
    }); sp += 1

    # 5. Self-Attention output projection
    block_submodules.append({
        "subexec_position": sp, "name": "self_attn.o_proj",
        "path": "model.layers.{i}.self_attn.o_proj",
        "type": "linear",
        "weights": [{"name": "weight", **_w([H, q_dim])}],
    }); sp += 1

    # 6. Post-attention residual add (no params — noted for execution graph)
    block_submodules.append({
        "subexec_position": sp, "name": "residual_add_1",
        "path": "model.layers.{i}",
        "type": "elementwise_add",
        "weights": [],
        "notes": "x = x + attn_output",
    }); sp += 1

    # 7. Post-Attention LayerNorm
    block_submodules.append({
        "subexec_position": sp, "name": "post_attention_layernorm",
        "path": "model.layers.{i}.post_attention_layernorm",
        "type": "rms_norm",
        "weights": [{"name": "weight", **_w([H])}],
    }); sp += 1

    if is_moe:
        # 8. MoE Router gate
        block_submodules.append({
            "subexec_position": sp, "name": "mlp.gate",
            "path": "model.layers.{i}.mlp.gate",
            "type": "linear_no_bias",
            "weights": [{"name": "weight", **_w([num_experts, H])}],
            "notes": f"Routes to top-{num_experts_per_tok} of {num_experts} experts",
        }); sp += 1

        # 9. Expert FFN blocks (one representative, repeated num_experts times)
        block_submodules.append({
            "subexec_position": sp, "name": "mlp.experts[k]",
            "path": "model.layers.{i}.mlp.experts.{k}",
            "type": "moe_expert_ffn",
            "repeat": num_experts,
            "weights": [
                {"name": "gate_proj.weight", **_w([moe_ffn, H])},
                {"name": "up_proj.weight",   **_w([moe_ffn, H])},
                {"name": "down_proj.weight", **_w([H, moe_ffn])},
            ],
            "notes": f"SwiGLU; only top-{num_experts_per_tok} are active per token",
        }); sp += 1

        if has_shared_expert:
            block_submodules.append({
                "subexec_position": sp, "name": "mlp.shared_expert",
                "path": "model.layers.{i}.mlp.shared_expert",
                "type": "shared_expert_ffn",
                "weights": [
                    {"name": "gate_proj.weight", **_w([shared_ffn, H])},
                    {"name": "up_proj.weight",   **_w([shared_ffn, H])},
                    {"name": "down_proj.weight", **_w([H, shared_ffn])},
                ],
                "notes": "Always-active shared expert (merged with expert sum)",
            }); sp += 1

        # 10. Expert weighted aggregation
        block_submodules.append({
            "subexec_position": sp, "name": "mlp.expert_aggregate",
            "path": "model.layers.{i}.mlp",
            "type": "weighted_sum",
            "weights": [],
            "notes": "Softmax-weighted sum of active expert outputs",
        }); sp += 1
    else:
        # Dense FFN
        dense_ffn = getattr(cfg, "intermediate_size", H * 4)
        block_submodules.append({
            "subexec_position": sp, "name": "mlp.gate_proj",
            "path": "model.layers.{i}.mlp.gate_proj",
            "type": "linear", "weights": [{"name": "weight", **_w([dense_ffn, H])}],
        }); sp += 1
        block_submodules.append({
            "subexec_position": sp, "name": "mlp.up_proj",
            "path": "model.layers.{i}.mlp.up_proj",
            "type": "linear", "weights": [{"name": "weight", **_w([dense_ffn, H])}],
        }); sp += 1
        block_submodules.append({
            "subexec_position": sp, "name": "mlp.down_proj",
            "path": "model.layers.{i}.mlp.down_proj",
            "type": "linear", "weights": [{"name": "weight", **_w([H, dense_ffn])}],
        }); sp += 1

    # 11. Post-MLP residual add
    block_submodules.append({
        "subexec_position": sp, "name": "residual_add_2",
        "path": "model.layers.{i}",
        "type": "elementwise_add",
        "weights": [],
        "notes": "x = x + mlp_output",
    })

    # ------------------------------------------------------------------
    # Top-level execution graph
    # ------------------------------------------------------------------

    exec_graph: list[dict] = []
    pos = 0

    exec_graph.append(_module(
        "model.embed_tokens", exec_pos=pos,
        module_type="embedding",
        weights=[{"name": "weight", **_w([V, H])}],
        notes=f"vocab_size={V}",
    )); pos += 1

    exec_graph.append(_module(
        "model.layers.{i}", exec_pos=pos,
        module_type="moe_transformer_block" if is_moe else "transformer_block",
        weights=[],
        repeat=L,
        submodules=block_submodules,
        notes=(
            f"MoE: {num_experts} experts, top-{num_experts_per_tok} active"
            + (", +1 shared expert" if has_shared_expert else "")
            if is_moe else f"Dense FFN"
        ),
    )); pos += 1

    exec_graph.append(_module(
        "model.norm", exec_pos=pos,
        module_type="rms_norm",
        weights=[{"name": "weight", **_w([H])}],
        notes="Final output norm before LM head",
    )); pos += 1

    exec_graph.append(_module(
        "lm_head", exec_pos=pos,
        module_type="linear_no_bias",
        weights=[{"name": "weight", **_w([V, H])}],
        notes="Unembedding projection to vocabulary logits",
    )); pos += 1

    # ------------------------------------------------------------------
    # Parameter count summary
    # ------------------------------------------------------------------

    def _prod(shape: list[int]) -> int:
        p = 1
        for s in shape: p *= s
        return p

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

    # Active params: only top-k experts active; shared expert always active
    def _count_active_params(modules: list[dict]) -> int:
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

    total_params  = _count_params(exec_graph)
    active_params = _count_active_params(exec_graph) if is_moe else total_params

    return {
        "model": repo_id,
        "architecture": {
            "model_type": getattr(cfg, "model_type", "unknown"),
            "num_hidden_layers": L,
            "hidden_size": H,
            "num_attention_heads": Nh,
            "num_key_value_heads": Nkv,
            "head_dim": head_dim,
            "gqa_ratio": Nh // Nkv,
            "vocab_size": V,
            "is_moe": is_moe,
            "num_experts": num_experts,
            "num_experts_per_tok": num_experts_per_tok,
            "moe_intermediate_size": moe_ffn if is_moe else None,
            "shared_expert": has_shared_expert,
            "shared_expert_intermediate_size": shared_ffn,
            "rope_theta": getattr(cfg, "rope_theta", None),
            "max_position_embeddings": getattr(cfg, "max_position_embeddings", None),
            "estimated_total_params": total_params,
            "estimated_active_params_per_token": active_params,
        },
        "execution_graph": exec_graph,
    }


@pytest.mark.integration
@pytest.mark.network
class TestQwen30BA3B:
    """Integration: Qwen3-30B-A3B MoE model via HuggingFace config."""

    # ------------------------------------------------------------------
    # Criterion 1: no full weight download
    # ------------------------------------------------------------------

    def test_no_safetensors_in_hf_cache(self, qwen_graph):
        """``from_huggingface`` must NOT download any ``.safetensors`` weight shards.

        The HuggingFace ``transformers`` library downloads *only* ``config.json``
        (plus optional tokenizer files) when ``AutoConfig.from_pretrained`` is
        called.  We verify this by inspecting the local cache.
        """
        try:
            import huggingface_hub
            cache_root = Path(huggingface_hub.constants.HF_HUB_CACHE)
        except Exception:
            pytest.skip("huggingface_hub not available — skipping cache check")

        repo_slug = QWEN_REPO.replace("/", "--")
        blobs_dir = cache_root / f"models--{repo_slug}"
        if blobs_dir.exists():
            shard_files = list(blobs_dir.rglob("*.safetensors"))
            assert not shard_files, (
                f"Weight shards unexpectedly present in HF cache "
                f"({len(shard_files)} file(s)): {[str(f) for f in shard_files[:3]]}"
            )

    def test_graph_has_metadata(self, qwen_graph):
        """Graph must expose hidden_size, num_heads, and layer count."""
        block = qwen_graph.get_node("transformer_block")
        assert block.meta.get("hidden_size", 0) > 0, "missing hidden_size"
        assert block.meta.get("repeat", 0) > 0, "missing layer count"
        assert block.meta.get("num_heads", 0) > 0, "missing num_heads"

    def test_detects_moe_template(self, qwen_graph):
        """Architecture template must resolve to 'moe' for a MoE model."""
        embed = qwen_graph.get_node("embedding")
        template = embed.meta.get("architecture_template", "")
        assert template == "moe", (
            f"Expected 'moe', got '{template}' "
            f"(model_type={embed.meta.get('model_type')!r})"
        )

    def test_num_experts_present(self, qwen_graph):
        """transformer_block.meta must contain num_experts > 0."""
        block = qwen_graph.get_node("transformer_block")
        assert block.meta.get("num_experts") is not None, "num_experts absent"
        assert block.meta["num_experts"] > 0

    # ------------------------------------------------------------------
    # Criterion 2: all three output formats
    # ------------------------------------------------------------------

    @pytest.fixture(scope="class")
    def qwen_outputs(self, qwen_graph) -> dict[str, Path]:
        return _render_all_formats(qwen_graph, "qwen_30b_a3b")

    def test_generates_svg(self, qwen_outputs):
        _assert_valid_svg(qwen_outputs["svg"])

    def test_generates_png(self, qwen_outputs):
        _assert_valid_png(qwen_outputs["png"])

    def test_generates_pdf(self, qwen_outputs):
        _assert_valid_pdf(qwen_outputs["pdf"])

    # ------------------------------------------------------------------
    # Criterion 3: sub-module close-plots
    # ------------------------------------------------------------------

    def test_submodule_close_plots(self, qwen_graph):
        """A micro SVG close-plot is generated for every node in the graph."""
        paths = _render_submodule_close_plots(qwen_graph, "qwen_30b_a3b")
        assert paths, "No sub-module close-plots were generated"
        for p in paths:
            _assert_valid_svg(p)

    # ------------------------------------------------------------------
    # Criterion 4: structured JSON manifest
    # ------------------------------------------------------------------

    def test_generates_structure_json(self, qwen_graph, qwen_config):
        """Write a full weight-module manifest with shapes and exec positions."""
        data = _build_structure_json(QWEN_REPO, qwen_config)
        out = OUTPUT_DIR / "qwen_30b_a3b_structure.json"
        out.write_text(json.dumps(data, indent=2), encoding="utf-8")

        # Top-level keys
        assert data["model"] == QWEN_REPO
        arch = data["architecture"]
        assert arch["num_hidden_layers"] > 0
        assert arch["hidden_size"] > 0
        assert arch["is_moe"] is True, "Qwen3-30B-A3B should be detected as MoE"
        assert arch["num_experts"] is not None and arch["num_experts"] > 1

        exec_graph = data["execution_graph"]
        # Must have at least: embedding, transformer_block, norm, lm_head
        assert len(exec_graph) >= 4

        # Exec positions must be sequential and start at 0
        positions = [e["exec_position"] for e in exec_graph]
        assert positions == list(range(len(exec_graph)))

        # Transformer block
        block = next((e for e in exec_graph if "transformer_block" in e["type"]), None)
        assert block is not None, "No transformer block in execution graph"
        assert block["repeat"] == arch["num_hidden_layers"]

        submodules = block["submodules"]
        names = [s["name"] for s in submodules]
        # Attention submodules
        assert any("q_proj" in n for n in names), "q_proj missing from block"
        assert any("k_proj" in n for n in names), "k_proj missing from block"
        assert any("v_proj" in n for n in names), "v_proj missing from block"
        assert any("o_proj" in n for n in names), "o_proj missing from block"
        # MoE submodules
        assert any("gate" in n or "router" in n for n in names), "MoE router missing"
        assert any("expert" in n for n in names), "Expert blocks missing"

        # Subexec positions are sequential within the block
        sub_positions = [s["subexec_position"] for s in submodules]
        assert sub_positions == list(range(len(submodules)))

        # q_proj weight shape matches architecture dimensions
        q_mod = next(s for s in submodules if s["name"] == "self_attn.q_proj")
        q_weight = next(w for w in q_mod["weights"] if w["name"] == "weight")
        H = arch["hidden_size"]
        Nh = arch["num_attention_heads"]
        head_dim = arch["head_dim"]
        assert q_weight["shape"] == [Nh * head_dim, H], (
            f"q_proj weight shape mismatch: {q_weight['shape']}"
        )

        # Parameter count sanity: estimated total ≈ 30B range
        assert arch["estimated_total_params"] > 1e8, "Suspiciously few total params"
        assert arch["estimated_active_params_per_token"] < arch["estimated_total_params"]

        assert out.exists()

    def test_generates_block_design_svg(self, qwen_graph, qwen_config):
        """Block design SVG: per-submodule param-scaled isometric view."""
        data = _build_structure_json(QWEN_REPO, qwen_config)
        out  = OUTPUT_DIR / "qwen_30b_a3b_block_design.svg"

        nd.Visualizer(style="paper_isometric").draw_block_design(data).save(str(out))

        assert out.exists(), f"Block design SVG not created: {out}"
        content = out.read_text(encoding="utf-8")
        assert "<svg" in content[:200], f"Output is not a valid SVG: {content[:80]}"

        # Must contain text for at least one annotation (param count or expert note)
        assert "<text" in content, "SVG has no text element — annotations missing"


# ===========================================================================
# Part 2 — unsloth/LTX-2.3-GGUF  (HTTP Range request, auto minimal range)
# ===========================================================================

@pytest.fixture(scope="module")
def ltx_ingestion():
    """Ingest the LTX-Video 2.3 GGUF model.

    Returns a tuple ``(graph, chosen_filename, bytes_fetched, full_file_bytes)``
    so individual tests can verify the "minimal range" criterion.
    """
    try:
        import gguf as _  # noqa: F401
    except ImportError:
        pytest.skip("gguf package not installed — run: pip install neuraldraft[hf]")

    try:
        from huggingface_hub import HfApi, list_repo_files
    except ImportError:
        pytest.skip("huggingface_hub not installed — skipping GGUF integration test")

    api = HfApi()

    # Discover GGUF files and find the full size of the one we'll probe.
    all_files = list(list_repo_files(GGUF_REPO))
    gguf_files = sorted(f for f in all_files if f.lower().endswith(".gguf"))
    if not gguf_files:
        pytest.skip(f"No .gguf files found in {GGUF_REPO}")

    preferred = [f for f in gguf_files if "Q4_K_M" in f.upper()]
    chosen_filename = preferred[0] if preferred else gguf_files[0]

    # Get the full file size to verify the range fraction later.
    try:
        model_info = api.model_info(GGUF_REPO, files_metadata=True)
        size_map = {s.rfilename: (s.size or 0) for s in model_info.siblings}
        full_size_bytes: int = size_map.get(chosen_filename, 0)
    except Exception:
        full_size_bytes = 0

    # ---- Track how many bytes from_gguf_url actually requests ----
    bytes_log: list[int] = []
    _original_from_gguf_url = _gguf_mod.from_gguf_url

    def _tracking_from_gguf_url(url: str, token=None, range_bytes: int = 5_242_880):
        bytes_log.append(range_bytes)
        return _original_from_gguf_url(url, token=token, range_bytes=range_bytes)

    _gguf_mod.from_gguf_url = _tracking_from_gguf_url
    try:
        graph = nd.from_huggingface_gguf(GGUF_REPO, filename=chosen_filename)
    finally:
        _gguf_mod.from_gguf_url = _original_from_gguf_url

    # bytes_log[-1] is the request size that ultimately succeeded.
    bytes_fetched = bytes_log[-1] if bytes_log else 0

    return graph, chosen_filename, bytes_fetched, full_size_bytes


@pytest.mark.integration
@pytest.mark.network
class TestLTXVideoGGUF:
    """Integration: unsloth/LTX-2.3-GGUF via adaptive HTTP Range requests."""

    # ------------------------------------------------------------------
    # Criterion 1: minimal range — no full-weight download
    # ------------------------------------------------------------------

    def test_auto_determines_minimal_range(self, ltx_ingestion):
        """The successful range request must be < 10 % of the full GGUF file.

        This proves that the adaptive probe fetched only the metadata header
        and not the model weights.
        """
        _graph, filename, bytes_fetched, full_size_bytes = ltx_ingestion

        assert bytes_fetched > 0, "No range request was recorded (bytes_fetched == 0)"

        if full_size_bytes > 0:
            # Sanity-check: a GGUF model should be at least a few hundred MB
            assert full_size_bytes > 100 * 1024 * 1024, (
                f"Expected a large GGUF (>100 MiB), got {full_size_bytes // (1024*1024)} MiB "
                f"for '{filename}' — is this the right file?"
            )
            fraction = bytes_fetched / full_size_bytes
            assert fraction < 0.10, (
                f"Range request was {bytes_fetched // (1024*1024)} MiB "
                f"but full file is {full_size_bytes // (1024*1024)} MiB "
                f"({fraction:.1%}) — expected < 10 %"
            )
        else:
            # Could not determine file size (private repo / API limit); just
            # assert the probe was within a reasonable bound (≤ 64 MiB).
            assert bytes_fetched <= 64 * 1024 * 1024, (
                f"Range request ({bytes_fetched // (1024*1024)} MiB) exceeded 64 MiB cap"
            )

    def test_graph_has_architecture_metadata(self, ltx_ingestion):
        """GGUF KV metadata must yield a non-trivial hidden_size."""
        graph, *_ = ltx_ingestion
        block = graph.get_node("transformer_block")
        assert block.meta.get("hidden_size", 0) > 0, (
            "hidden_size missing — KV metadata was not parsed from GGUF header"
        )
        assert block.meta.get("repeat", 0) > 0, "layer count (repeat) is zero"

    def test_architecture_template_detected(self, ltx_ingestion):
        """general.architecture from the GGUF KV section must map to a template."""
        graph, *_ = ltx_ingestion
        # embedding node stores architecture_template when GGUF KV contains
        # general.architecture; for unknown arch it falls back to "transformer"
        if "embedding" in graph:
            embed = graph.get_node("embedding")
            template = embed.meta.get("architecture_template")
            assert template is not None, (
                "architecture_template not set — _read_gguf_metadata may have failed"
            )

    # ------------------------------------------------------------------
    # Criterion 2: all three output formats
    # ------------------------------------------------------------------

    @pytest.fixture(scope="class")
    def ltx_outputs(self, ltx_ingestion) -> dict[str, Path]:
        graph, *_ = ltx_ingestion
        return _render_all_formats(graph, "ltx_video_2_3")

    def test_generates_svg(self, ltx_outputs):
        _assert_valid_svg(ltx_outputs["svg"])

    def test_generates_png(self, ltx_outputs):
        _assert_valid_png(ltx_outputs["png"])

    def test_generates_pdf(self, ltx_outputs):
        _assert_valid_pdf(ltx_outputs["pdf"])

    # ------------------------------------------------------------------
    # Criterion 3: sub-module close-plots
    # ------------------------------------------------------------------

    def test_submodule_close_plots(self, ltx_ingestion):
        """A micro SVG close-plot must be generated for every node in the graph."""
        graph, *_ = ltx_ingestion
        paths = _render_submodule_close_plots(graph, "ltx_video_2_3")
        assert paths, "No sub-module close-plots were generated"
        for p in paths:
            _assert_valid_svg(p)
