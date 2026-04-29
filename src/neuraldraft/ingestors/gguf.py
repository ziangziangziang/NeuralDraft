"""GGUF and safetensors ingestors.

Parses weight key patterns to recover layer count, layer types, and hidden
dimensions without loading tensor data.  For GGUF files the KV metadata
section (``general.architecture``, ``{arch}.block_count``, etc.) is read
to produce richer :class:`~neuraldraft.ingestors.graph.LogicalGraph` nodes
that include template information, head counts, and MoE parameters.

A :func:`from_gguf_url` helper uses HTTP Range requests so remote GGUF
files hosted on Hugging Face can be visualised without a full download.

Requires: ``pip install neuraldraft[hf]``
"""

from __future__ import annotations

import re
import struct
import urllib.request
from pathlib import Path

from neuraldraft.architecture import architecture_template_for_model_type
from neuraldraft.ingestors.graph import Edge, LogicalGraph, Node, NodeType


# ---------------------------------------------------------------------------
# GGUF general.architecture → NeuralDraft template mapping
# ---------------------------------------------------------------------------

_GGUF_ARCH_TO_TEMPLATE: dict[str, str] = {
    # Decoder-only LLMs
    "llama": "transformer",
    "mistral": "transformer",
    "gpt2": "transformer",
    "gpt-j": "transformer",
    "gpt-neox": "transformer",
    "falcon": "transformer",
    "gemma": "transformer",
    "phi2": "transformer",
    "phi3": "transformer",
    "stablelm": "transformer",
    "mamba": "transformer",
    "qwen2": "transformer",
    "qwen3": "transformer",
    "deepseek2": "transformer",
    "command-r": "transformer",
    "starcoder": "transformer",
    "refact": "transformer",
    "bloom": "transformer",
    # Encoder-only / encoder-decoder
    "bert": "transformer",
    "nomic-bert": "transformer",
    "t5": "transformer",
    # MoE
    "mixtral": "moe",
    "qwen2moe": "moe",
    "qwen3moe": "moe",
    "deepseek2moe": "moe",
}


# ---------------------------------------------------------------------------
# Key pattern → NodeType mapping
# ---------------------------------------------------------------------------

# Patterns are tried in order; first match wins.
_GGUF_LAYER_PATTERNS: list[tuple[re.Pattern, NodeType, str]] = [
    (re.compile(r"blk\.(\d+)\.attn_"), NodeType.ATTENTION, "Attention"),
    (re.compile(r"blk\.(\d+)\.ffn_"), NodeType.LINEAR, "FFN"),
    (re.compile(r"blk\.(\d+)\.attn_norm"), NodeType.NORM, "AttnNorm"),
    (re.compile(r"blk\.(\d+)\.ffn_norm"), NodeType.NORM, "FFNNorm"),
    # Generic layer patterns for other formats
    (re.compile(r"layers?[._](\d+)[._]self_attn"), NodeType.ATTENTION, "SelfAttn"),
    (re.compile(r"layers?[._](\d+)[._]mlp"), NodeType.LINEAR, "MLP"),
    (re.compile(r"h\.(\d+)\.attn"), NodeType.ATTENTION, "Attention"),
    (re.compile(r"h\.(\d+)\.mlp"), NodeType.LINEAR, "MLP"),
]

_EMBED_PATTERNS = re.compile(r"(token_embd|embed_tokens|wte|embedding)", re.IGNORECASE)
_HEAD_PATTERNS = re.compile(r"(output\.weight|lm_head|unembedding)", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Lightweight GGUF header-only parser (no GGUFReader, no full file needed)
# ---------------------------------------------------------------------------

_GGUF_MAGIC = 0x46554747  # b"GGUF" in little-endian

# GGUFMetadataValueType → (byte_size, struct_format) for scalar primitives
_GGUF_SCALAR_FMTS: dict[int, tuple[int, str]] = {
    0:  (1, "B"),   # UINT8
    1:  (1, "b"),   # INT8
    2:  (2, "H"),   # UINT16
    3:  (2, "h"),   # INT16
    4:  (4, "I"),   # UINT32
    5:  (4, "i"),   # INT32
    6:  (4, "f"),   # FLOAT32
    7:  (1, "?"),   # BOOL
    10: (8, "Q"),   # UINT64
    11: (8, "q"),   # INT64
    12: (8, "d"),   # FLOAT64
}
# STRING = 8, ARRAY = 9 — handled inline


def _parse_gguf_header_bytes(
    data: bytes,
) -> tuple[dict, list[tuple[str, tuple]]]:
    """Parse a GGUF file or partial GGUF header from raw bytes.

    Reads the GGUF magic/version, all KV metadata pairs, and (if the data
    extends far enough) the tensor info section.  The tensor *data* section is
    intentionally never accessed, so a range-fetched partial file is fine as
    long as it covers the entire metadata KV section.

    Args:
        data: Raw bytes from a GGUF file (may be truncated after the metadata
            section — tensor info parsing gracefully yields a partial list).

    Returns:
        ``(kv, tensors)`` where *kv* maps every parsed metadata key to its
        Python value, and *tensors* is a list of ``(name, dims)`` pairs with
        the dimension tuple in GGUF storage order.

    Raises:
        ValueError: If the magic number is wrong or the GGUF version is
            unsupported.
        EOFError: If the data is truncated *before* the end of the KV section
            (i.e. we need a larger range to get the architecture metadata).
    """
    pos = 0

    def _read(n: int) -> bytes:
        nonlocal pos
        end = pos + n
        if end > len(data):
            raise EOFError(
                f"GGUF data truncated: need {n} byte(s) at offset {pos}, "
                f"but only {len(data) - pos} byte(s) remain (total={len(data)})"
            )
        chunk = data[pos:end]
        pos = end
        return chunk

    def _u32() -> int:
        return struct.unpack_from("<I", _read(4))[0]

    def _u64() -> int:
        return struct.unpack_from("<Q", _read(8))[0]

    def _gguf_str() -> str:
        length = _u64()
        return _read(length).decode("utf-8", errors="replace")

    def _value(vtype: int):
        if vtype in _GGUF_SCALAR_FMTS:
            size, fmt = _GGUF_SCALAR_FMTS[vtype]
            return struct.unpack_from(f"<{fmt}", _read(size))[0]
        if vtype == 8:  # STRING
            return _gguf_str()
        if vtype == 9:  # ARRAY
            elem_type = _u32()
            count = _u64()
            return [_value(elem_type) for _ in range(count)]
        raise ValueError(f"Unknown GGUF metadata type: {vtype}")

    magic = _u32()
    if magic != _GGUF_MAGIC:
        raise ValueError(
            f"Not a GGUF file: magic={magic:#010x} (expected {_GGUF_MAGIC:#010x})"
        )
    version = _u32()
    if version not in (1, 2, 3):
        raise ValueError(f"Unsupported GGUF version: {version}")
    tensor_count = _u64()
    kv_count = _u64()

    # KV metadata — raises EOFError if truncated mid-section
    kv: dict = {}
    for _ in range(kv_count):
        key = _gguf_str()
        vtype = _u32()
        kv[key] = _value(vtype)

    # Tensor info — gracefully partial; data may end here
    tensors: list[tuple[str, tuple]] = []
    for _ in range(tensor_count):
        try:
            name = _gguf_str()
            n_dims = _u32()
            dims = tuple(_u64() for _ in range(n_dims))
            _dtype = _u32()   # quantisation type (ignored)
            _offset = _u64()  # offset into data section (ignored)
            tensors.append((name, dims))
        except EOFError:
            break  # truncated mid tensor-info — return what we have

    return kv, tensors


def _read_gguf_metadata_from_kv(kv: dict) -> dict:
    """Convert a raw KV dict (from :func:`_parse_gguf_header_bytes`) to the
    NeuralDraft metadata dict consumed by :func:`_keys_to_graph`.
    """
    arch: str = kv.get("general.architecture") or ""
    template = architecture_template_for_model_type(arch) if arch else "transformer"

    def _int(key: str) -> int | None:
        val = kv.get(key)
        return int(val) if val is not None else None

    return {
        "arch": arch or None,
        "template": template,
        "num_layers": _int(f"{arch}.block_count"),
        "hidden_size": _int(f"{arch}.embedding_length"),
        "intermediate_size": _int(f"{arch}.feed_forward_length"),
        "num_heads": _int(f"{arch}.attention.head_count"),
        "num_experts": _int(f"{arch}.expert_count"),
        "num_experts_per_tok": _int(f"{arch}.expert_used_count"),
        "vocab_size": _int("tokenizer.ggml.token_count") or _int("general.vocab_size"),
    }


# ---------------------------------------------------------------------------
# GGUF KV metadata helpers
# ---------------------------------------------------------------------------

def _get_gguf_field(reader, name: str) -> str | int | None:
    """Safely extract a scalar value from a GGUFReader's fields dict.

    Handles both string fields (returns decoded UTF-8 str) and integer/uint
    fields (returns Python int).  Returns None if the field is absent.
    """
    if name not in reader.fields:
        return None
    field = reader.fields[name]
    # ReaderField.parts is a list of numpy array segments.
    # The last part holds the actual payload for scalar/string fields.
    try:
        data = field.parts[-1]
        if field.types and field.types[-1].name in (
            "STRING", "UINT8", "INT8", "UINT16", "INT16",
            "UINT32", "INT32", "UINT64", "INT64",
        ):
            if field.types[-1].name == "STRING":
                return bytes(data).decode("utf-8", errors="replace")
            return int(data[0])
        # Fallback: attempt a plain int cast
        return int(data[0])
    except Exception:
        return None


def _read_gguf_metadata(reader) -> dict:
    """Extract architecture hyperparameters from a GGUFReader's KV fields.

    Returns a dict with keys: ``arch``, ``template``, ``num_layers``,
    ``hidden_size``, ``intermediate_size``, ``num_heads``,
    ``num_experts``, ``num_experts_per_tok``, ``vocab_size``.
    Values are None when the corresponding field is absent.
    """
    arch = _get_gguf_field(reader, "general.architecture") or ""
    template = architecture_template_for_model_type(arch) if arch else "transformer"

    def kv(key: str) -> str | int | None:
        return _get_gguf_field(reader, key)

    num_layers = kv(f"{arch}.block_count")
    hidden_size = kv(f"{arch}.embedding_length")
    intermediate_size = kv(f"{arch}.feed_forward_length")
    num_heads = kv(f"{arch}.attention.head_count")
    num_experts = kv(f"{arch}.expert_count")
    num_experts_per_tok = kv(f"{arch}.expert_used_count")
    vocab_size = kv("tokenizer.ggml.token_count") or kv("general.vocab_size")

    return {
        "arch": arch or None,
        "template": template,
        "num_layers": int(num_layers) if num_layers is not None else None,
        "hidden_size": int(hidden_size) if hidden_size is not None else None,
        "intermediate_size": int(intermediate_size) if intermediate_size is not None else None,
        "num_heads": int(num_heads) if num_heads is not None else None,
        "num_experts": int(num_experts) if num_experts is not None else None,
        "num_experts_per_tok": int(num_experts_per_tok) if num_experts_per_tok is not None else None,
        "vocab_size": int(vocab_size) if vocab_size is not None else None,
    }


def _extract_block_index(key: str) -> int | None:
    """Return the block/layer index from a weight key string, or None."""
    for pattern, _, _ in _GGUF_LAYER_PATTERNS:
        m = pattern.search(key)
        if m:
            return int(m.group(1))
    return None


def _keys_to_graph(
    keys: list[str],
    shapes: dict[str, tuple] | None = None,
    metadata: dict | None = None,
) -> LogicalGraph:
    """Build a LogicalGraph from a list of weight key strings.

    Args:
        keys: List of weight tensor key strings.
        shapes: Optional dict mapping key → shape tuple, used to infer hidden_size.
        metadata: Optional dict from :func:`_read_gguf_metadata`.  When provided,
            its values take precedence over shape-inferred values and the graph
            nodes are enriched with ``num_heads``, ``intermediate_size``,
            ``template``, and MoE parameters.

    Returns:
        A :class:`~neuraldraft.ingestors.graph.LogicalGraph`.
    """
    shapes = shapes or {}
    metadata = metadata or {}

    # Find max block index to determine layer count
    block_indices: set[int] = set()
    for key in keys:
        idx = _extract_block_index(key)
        if idx is not None:
            block_indices.add(idx)

    num_layers = metadata.get("num_layers") or (
        max(block_indices) + 1 if block_indices else 1
    )

    # Infer hidden_size from attention key shapes if not in metadata
    hidden_size = metadata.get("hidden_size")
    if hidden_size is None:
        hidden_size = 768  # default fallback
        for key, shape in shapes.items():
            if re.search(r"(attn_k|self_attn.q_proj|attn.q_proj)", key):
                if len(shape) >= 1:
                    hidden_size = shape[-1]
                    break

    num_heads = metadata.get("num_heads")
    intermediate_size = metadata.get("intermediate_size") or hidden_size * 4
    num_experts = metadata.get("num_experts")
    num_experts_per_tok = metadata.get("num_experts_per_tok") or 2
    vocab_size = metadata.get("vocab_size")
    template = metadata.get("template", "transformer")

    has_embedding = any(_EMBED_PATTERNS.search(k) for k in keys)
    has_head = any(_HEAD_PATTERNS.search(k) for k in keys)

    # ---------------------------------------------------------------------------
    # Estimate learnable parameter counts from tensor shapes
    # ---------------------------------------------------------------------------
    # Per-block param count: sum element counts for all tensors in block 0
    block_param_count = 0
    if shapes:
        for key, shape in shapes.items():
            if re.match(r"blk\.0\.", key):
                count = 1
                for dim in shape:
                    count *= int(dim)
                block_param_count += count
    if block_param_count == 0:
        # Fallback: 4H² (attention) + 3H² (SwiGLU-style FFN)
        block_param_count = 7 * hidden_size * hidden_size

    # Embedding param count from its tensor shape, or estimate
    embed_param_count = 0
    if shapes:
        for key, shape in shapes.items():
            if _EMBED_PATTERNS.search(key):
                count = 1
                for dim in shape:
                    count *= int(dim)
                embed_param_count = count
                break
    if embed_param_count == 0:
        fallback_vocab = vocab_size or 32000
        embed_param_count = fallback_vocab * hidden_size

    head_param_count = embed_param_count  # typically weight-tied

    g = LogicalGraph()

    if has_embedding:
        embed_meta: dict = {"hidden_size": hidden_size, "param_count": embed_param_count}
        if vocab_size:
            embed_meta["vocab_size"] = vocab_size
        # Needed by _resolve_template() in api.py
        if template:
            embed_meta["architecture_template"] = template
        if metadata.get("arch"):
            embed_meta["model_type"] = metadata["arch"]
        g.add_node(Node(
            id="embedding",
            type=NodeType.EMBEDDING,
            label="Token Embedding",
            meta=embed_meta,
        ))

    # Single representative block node (abbreviated)
    block_meta: dict = {
        "hidden_size": hidden_size,
        "repeat": num_layers,
        "abbreviated": True,
        "param_count": block_param_count,
        "intermediate_size": intermediate_size,
        "template": template,
    }
    if num_heads is not None:
        block_meta["num_heads"] = num_heads
    if num_experts is not None:
        block_meta["num_experts"] = num_experts
        block_meta["num_experts_per_tok"] = num_experts_per_tok

    g.add_node(Node(
        id="transformer_block",
        type=NodeType.ATTENTION,
        label=f"{'MoE ' if num_experts else ''}Transformer Block",
        meta=block_meta,
    ))

    if has_embedding:
        g.add_edge(Edge(src="embedding", dst="transformer_block"))

    if has_head:
        g.add_node(Node(
            id="lm_head",
            type=NodeType.OUTPUT_HEAD,
            label="LM Head",
            meta={"hidden_size": hidden_size, "param_count": head_param_count},
        ))
        g.add_edge(Edge(src="transformer_block", dst="lm_head"))

    return g


def from_gguf(path: str) -> LogicalGraph:
    """Load model structure from a GGUF file.

    Args:
        path: Path to the ``.gguf`` file.

    Returns:
        A :class:`~neuraldraft.ingestors.graph.LogicalGraph`.

    Raises:
        ImportError: If the ``gguf`` package is not installed.
        FileNotFoundError: If *path* does not exist.
    """
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"GGUF file not found: {path}")

    try:
        import gguf
        reader = gguf.GGUFReader(path, mode="r")
    except ImportError as exc:
        raise ImportError(
            "GGUF ingestion requires the `gguf` package.\n"
            "Install with: pip install neuraldraft[hf]"
        ) from exc

    metadata = _read_gguf_metadata(reader)
    keys = [t.name for t in reader.tensors]
    shapes = {t.name: tuple(t.shape) for t in reader.tensors}
    return _keys_to_graph(keys, shapes, metadata)


def from_safetensors(path: str) -> LogicalGraph:
    """Load model structure from a safetensors file.

    Args:
        path: Path to the ``.safetensors`` file.

    Returns:
        A :class:`~neuraldraft.ingestors.graph.LogicalGraph`.

    Raises:
        ImportError: If the ``safetensors`` package is not installed.
        FileNotFoundError: If *path* does not exist.
    """
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Safetensors file not found: {path}")

    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError(
            "Safetensors ingestion requires the `safetensors` package.\n"
            "Install with: pip install neuraldraft[hf]"
        ) from exc

    with safe_open(path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        shapes = {k: tuple(f.get_tensor(k).shape) for k in keys}

    return _keys_to_graph(keys, shapes)


def from_huggingface_gguf(
    repo_id: str,
    filename: str | None = None,
    token: str | None = None,
    max_range_bytes: int = 64 * 1024 * 1024,
) -> LogicalGraph:
    """Load model structure from a GGUF file hosted on Hugging Face Hub.

    Automatically selects the best GGUF file (Q4_K_M preferred, otherwise
    alphabetically first) and fetches **only** the metadata header via an HTTP
    Range request — the model weights are never downloaded.

    The initial range probe is 1 MiB.  On failure the range is quadrupled
    (1 → 4 → 16 → 64 MiB) until either a successful parse or *max_range_bytes*
    is exceeded.  For typical LLM GGUF files (≤ 70 B params) 1–4 MiB is
    usually sufficient.

    Args:
        repo_id: HuggingFace model repository id,
            e.g. ``"unsloth/LTX-2.3-GGUF"``.
        filename: Specific ``.gguf`` file within the repo.  If None, a file
            is selected automatically as described above.
        token: Optional HF access token for gated repositories.
        max_range_bytes: Upper bound on the adaptive probe (default 64 MiB).

    Returns:
        A :class:`~neuraldraft.ingestors.graph.LogicalGraph`.

    Raises:
        ImportError: If ``gguf`` or ``huggingface_hub`` are not installed.
        ValueError: If no ``.gguf`` files are found in *repo_id*.
        RuntimeError: If the metadata cannot be parsed within *max_range_bytes*.

    Example::

        from neuraldraft.ingestors.gguf import from_huggingface_gguf

        graph = from_huggingface_gguf("unsloth/LTX-2.3-GGUF")
    """
    try:
        from huggingface_hub import hf_hub_url, list_repo_files
    except ImportError as exc:
        raise ImportError(
            "from_huggingface_gguf requires `huggingface_hub`.\n"
            "Install with: pip install neuraldraft[hf]"
        ) from exc

    if filename is None:
        all_files = list(list_repo_files(repo_id, token=token))
        gguf_files = sorted(f for f in all_files if f.lower().endswith(".gguf"))
        if not gguf_files:
            raise ValueError(f"No .gguf files found in repository '{repo_id}'")
        # Prefer Q4_K_M for a compact but well-rounded representation.
        preferred = [f for f in gguf_files if "Q4_K_M" in f.upper()]
        filename = preferred[0] if preferred else gguf_files[0]

    url = hf_hub_url(repo_id, filename)

    # Adaptive range probe: 1 MiB → 4 MiB → 16 MiB → … → max_range_bytes
    # from_gguf_url now uses _parse_gguf_header_bytes (no GGUFReader), so it
    # raises EOFError when the fetched slice is too small and ValueError for
    # genuine format problems.  Only EOFError triggers a larger retry.
    attempt_bytes = 1 * 1024 * 1024
    last_exc: Exception | None = None
    while attempt_bytes <= max_range_bytes:
        try:
            return from_gguf_url(url, token=token, range_bytes=attempt_bytes)
        except ImportError:
            raise  # missing package — no point retrying
        except EOFError as exc:
            # Not enough data yet — fetch a larger slice.
            last_exc = exc
            attempt_bytes *= 4
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            attempt_bytes *= 4

    raise RuntimeError(
        f"Could not parse GGUF metadata for '{repo_id}/{filename}' "
        f"within {max_range_bytes // (1024 * 1024)} MiB"
    ) from last_exc


def from_gguf_url(
    url: str,
    token: str | None = None,
    range_bytes: int = 5_242_880,
) -> LogicalGraph:
    """Load model structure from a remote GGUF file using an HTTP Range request.

    Only the first *range_bytes* bytes are downloaded, which contains the GGUF
    header, KV metadata, and tensor-info section — but none of the actual weight
    data.  The default of 5 MB is sufficient for most models up to ~70 B
    parameters.  For very large MoE models (e.g. Mixtral 8×22B) you may need to
    increase *range_bytes* to 20–50 MB.

    Args:
        url: Direct URL to the ``.gguf`` file (e.g. a Hugging Face CDN link).
        token: Optional access token sent as ``Authorization: Bearer <token>``.
            Required for gated repositories.
        range_bytes: Number of bytes to fetch from the start of the file.
            Defaults to 5 MiB.

    Returns:
        A :class:`~neuraldraft.ingestors.graph.LogicalGraph`.

    Raises:
        ImportError: If the ``gguf`` package is not installed.
        urllib.error.URLError: If the request fails.

    Example::

        from neuraldraft.ingestors.gguf import from_gguf_url

        graph = from_gguf_url(
            "https://huggingface.co/TheBloke/Llama-2-7B-GGUF/resolve/main/"
            "llama-2-7b.Q4_K_M.gguf"
        )
    """
    headers: dict[str, str] = {"Range": f"bytes=0-{range_bytes - 1}"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers)

    with urllib.request.urlopen(req) as response:  # noqa: S310 — URL is caller-controlled
        data = response.read()

    # Parse the header bytes directly — no GGUFReader, no temp file.
    # _parse_gguf_header_bytes raises EOFError if the slice is too small to
    # cover the entire KV metadata section; from_huggingface_gguf retries with
    # a larger range in that case.
    kv, tensors = _parse_gguf_header_bytes(data)
    metadata = _read_gguf_metadata_from_kv(kv)
    keys = [name for name, _shape in tensors]
    shapes = {name: dims for name, dims in tensors}
    return _keys_to_graph(keys, shapes, metadata)
