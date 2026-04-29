"""Tests for GGUF/safetensors ingestor (key-pattern parsing only, no real files)."""

import io
import struct
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from neuraldraft.ingestors.gguf import (
    _extract_block_index,
    _get_gguf_field,
    _keys_to_graph,
    _read_gguf_metadata,
    from_gguf_url,
)
from neuraldraft.ingestors.graph import NodeType


class TestExtractBlockIndex:
    def test_gguf_attn_key(self):
        assert _extract_block_index("blk.3.attn_k.weight") == 3

    def test_gguf_ffn_key(self):
        assert _extract_block_index("blk.15.ffn_gate.weight") == 15

    def test_generic_layers_key(self):
        assert _extract_block_index("layers.7.self_attn.q_proj.weight") == 7

    def test_gpt_h_key(self):
        assert _extract_block_index("h.11.attn.c_attn.weight") == 11

    def test_non_matching_key(self):
        assert _extract_block_index("token_embd.weight") is None


class TestKeysToGraph:
    def _make_keys(self, num_layers: int) -> list[str]:
        keys = ["token_embd.weight", "output.weight"]
        for i in range(num_layers):
            keys += [
                f"blk.{i}.attn_k.weight",
                f"blk.{i}.attn_q.weight",
                f"blk.{i}.attn_v.weight",
                f"blk.{i}.ffn_gate.weight",
                f"blk.{i}.ffn_up.weight",
            ]
        return keys

    def test_layer_count(self):
        keys = self._make_keys(8)
        graph = _keys_to_graph(keys)
        block = graph.get_node("transformer_block")
        assert block.meta["repeat"] == 8

    def test_embedding_detected(self):
        keys = self._make_keys(4)
        graph = _keys_to_graph(keys)
        assert "embedding" in graph

    def test_lm_head_detected(self):
        keys = self._make_keys(4)
        graph = _keys_to_graph(keys)
        assert "lm_head" in graph

    def test_hidden_size_from_shape(self):
        keys = ["blk.0.attn_k.weight"]
        shapes = {"blk.0.attn_k.weight": (256, 512)}
        graph = _keys_to_graph(keys, shapes)
        block = graph.get_node("transformer_block")
        assert block.meta["hidden_size"] == 512

    def test_empty_keys_single_block(self):
        graph = _keys_to_graph([])
        assert "transformer_block" in graph
        assert graph.get_node("transformer_block").meta["repeat"] == 1

    # ------------------------------------------------------------------
    # Tests for metadata-enriched _keys_to_graph
    # ------------------------------------------------------------------

    def test_metadata_overrides_layer_count(self):
        keys = self._make_keys(4)
        graph = _keys_to_graph(keys, metadata={"num_layers": 32, "template": "transformer"})
        assert graph.get_node("transformer_block").meta["repeat"] == 32

    def test_metadata_overrides_hidden_size(self):
        keys = ["blk.0.attn_k.weight"]
        shapes = {"blk.0.attn_k.weight": (512, 512)}
        graph = _keys_to_graph(keys, shapes, metadata={"hidden_size": 4096, "template": "transformer"})
        assert graph.get_node("transformer_block").meta["hidden_size"] == 4096

    def test_metadata_sets_architecture_template(self):
        keys = self._make_keys(2)
        graph = _keys_to_graph(keys, metadata={"template": "moe", "arch": "mixtral"})
        embed = graph.get_node("embedding")
        assert embed.meta["architecture_template"] == "moe"
        assert embed.meta["model_type"] == "mixtral"

    def test_metadata_sets_num_heads(self):
        keys = self._make_keys(2)
        graph = _keys_to_graph(keys, metadata={"num_heads": 32, "template": "transformer"})
        assert graph.get_node("transformer_block").meta["num_heads"] == 32

    def test_metadata_sets_intermediate_size(self):
        keys = self._make_keys(2)
        graph = _keys_to_graph(keys, metadata={"intermediate_size": 11008, "template": "transformer"})
        assert graph.get_node("transformer_block").meta["intermediate_size"] == 11008

    def test_metadata_sets_num_experts(self):
        keys = self._make_keys(2)
        graph = _keys_to_graph(keys, metadata={"num_experts": 8, "num_experts_per_tok": 2, "template": "moe"})
        block = graph.get_node("transformer_block")
        assert block.meta["num_experts"] == 8
        assert block.meta["num_experts_per_tok"] == 2
        assert "MoE" in block.label

    def test_metadata_none_is_backward_compatible(self):
        """Passing no metadata must not break existing behaviour."""
        keys = self._make_keys(6)
        graph = _keys_to_graph(keys, metadata=None)
        assert graph.get_node("transformer_block").meta["repeat"] == 6

    def test_full_metadata_integration(self):
        """All metadata fields are reflected correctly in the graph."""
        keys = self._make_keys(32)
        meta = {
            "arch": "llama",
            "template": "transformer",
            "num_layers": 32,
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_heads": 32,
            "num_experts": None,
            "num_experts_per_tok": None,
            "vocab_size": 32000,
        }
        graph = _keys_to_graph(keys, metadata=meta)
        block = graph.get_node("transformer_block")
        embed = graph.get_node("embedding")
        assert block.meta["repeat"] == 32
        assert block.meta["hidden_size"] == 4096
        assert block.meta["intermediate_size"] == 11008
        assert block.meta["num_heads"] == 32
        assert "num_experts" not in block.meta
        assert embed.meta["architecture_template"] == "transformer"
        assert embed.meta["model_type"] == "llama"
        assert embed.meta["vocab_size"] == 32000


# ---------------------------------------------------------------------------
# _get_gguf_field tests (using a mock reader)
# ---------------------------------------------------------------------------

def _make_mock_reader(fields: dict) -> MagicMock:
    """Return a minimal mock GGUFReader with the given fields dict."""
    reader = MagicMock()
    reader.fields = fields
    return reader


def _make_string_field(value: str) -> MagicMock:
    import numpy as np
    field = MagicMock()
    field.parts = [np.frombuffer(value.encode("utf-8"), dtype=np.uint8)]
    field.types = [MagicMock(name="STRING")]
    field.types[-1].name = "STRING"
    return field


def _make_int_field(value: int) -> MagicMock:
    import numpy as np
    field = MagicMock()
    field.parts = [np.array([value], dtype=np.uint32)]
    field.types = [MagicMock(name="UINT32")]
    field.types[-1].name = "UINT32"
    return field


class TestGetGgufField:
    def test_returns_none_for_missing_field(self):
        reader = _make_mock_reader({})
        assert _get_gguf_field(reader, "general.architecture") is None

    def test_extracts_string_field(self):
        reader = _make_mock_reader({"general.architecture": _make_string_field("llama")})
        result = _get_gguf_field(reader, "general.architecture")
        assert result == "llama"

    def test_extracts_int_field(self):
        reader = _make_mock_reader({"llama.block_count": _make_int_field(32)})
        result = _get_gguf_field(reader, "llama.block_count")
        assert result == 32


class TestReadGgufMetadata:
    def _make_llama_reader(self) -> MagicMock:
        fields = {
            "general.architecture": _make_string_field("llama"),
            "llama.block_count": _make_int_field(32),
            "llama.embedding_length": _make_int_field(4096),
            "llama.feed_forward_length": _make_int_field(11008),
            "llama.attention.head_count": _make_int_field(32),
            "tokenizer.ggml.token_count": _make_int_field(32000),
        }
        return _make_mock_reader(fields)

    def test_arch_extracted(self):
        meta = _read_gguf_metadata(self._make_llama_reader())
        assert meta["arch"] == "llama"

    def test_template_resolved(self):
        meta = _read_gguf_metadata(self._make_llama_reader())
        assert meta["template"] == "transformer"

    def test_num_layers_extracted(self):
        meta = _read_gguf_metadata(self._make_llama_reader())
        assert meta["num_layers"] == 32

    def test_hidden_size_extracted(self):
        meta = _read_gguf_metadata(self._make_llama_reader())
        assert meta["hidden_size"] == 4096

    def test_intermediate_size_extracted(self):
        meta = _read_gguf_metadata(self._make_llama_reader())
        assert meta["intermediate_size"] == 11008

    def test_num_heads_extracted(self):
        meta = _read_gguf_metadata(self._make_llama_reader())
        assert meta["num_heads"] == 32

    def test_vocab_size_from_tokenizer_field(self):
        meta = _read_gguf_metadata(self._make_llama_reader())
        assert meta["vocab_size"] == 32000

    def test_missing_fields_are_none(self):
        reader = _make_mock_reader({})
        meta = _read_gguf_metadata(reader)
        assert meta["arch"] is None
        assert meta["num_layers"] is None
        assert meta["hidden_size"] is None

    def test_mixtral_resolves_to_moe_template(self):
        fields = {"general.architecture": _make_string_field("mixtral")}
        reader = _make_mock_reader(fields)
        meta = _read_gguf_metadata(reader)
        assert meta["template"] == "moe"

    def test_unknown_arch_falls_back_to_transformer(self):
        fields = {"general.architecture": _make_string_field("totally_new_arch")}
        reader = _make_mock_reader(fields)
        meta = _read_gguf_metadata(reader)
        assert meta["template"] == "transformer"


# ---------------------------------------------------------------------------
# Helpers shared by header-parser and from_gguf_url tests
# ---------------------------------------------------------------------------

def _build_gguf_header(
    arch: str = "llama",
    block_count: int = 4,
    embedding_length: int = 512,
    head_count: int = 8,
    token_count: int = 32000,
    tensor_names: list[str] | None = None,
    tensor_dims: list[tuple] | None = None,
) -> bytes:
    """Build a minimal but structurally valid GGUF v3 header (no tensor data).

    Produces bytes that can be parsed by ``_parse_gguf_header_bytes`` without
    any network I/O or the full gguf library.
    """
    body = bytearray()

    def wr_str(s: str) -> None:
        enc = s.encode("utf-8")
        body.extend(struct.pack("<Q", len(enc)))
        body.extend(enc)

    def wr_kv_str(key: str, val: str) -> None:
        wr_str(key)
        body.extend(struct.pack("<I", 8))   # STRING type
        wr_str(val)

    def wr_kv_u32(key: str, val: int) -> None:
        wr_str(key)
        body.extend(struct.pack("<I", 4))   # UINT32 type
        body.extend(struct.pack("<I", val))

    kv_writers = [
        lambda: wr_kv_str("general.architecture", arch),
        lambda: wr_kv_u32(f"{arch}.block_count", block_count),
        lambda: wr_kv_u32(f"{arch}.embedding_length", embedding_length),
        lambda: wr_kv_u32(f"{arch}.attention.head_count", head_count),
        lambda: wr_kv_u32("tokenizer.ggml.token_count", token_count),
    ]
    for fn in kv_writers:
        fn()

    # Tensor info section (no actual data bytes needed)
    tensor_info = bytearray()
    tensors = list(zip(tensor_names or [], tensor_dims or []))
    for name, dims in tensors:
        wr_str(name)  # writes into body — actually we need to write into tensor_info
        # Redo: tensor_info needs its own writer
    # Rebuild: move tensor info out of body, write separately
    body.clear()
    for fn in kv_writers:
        fn()

    tensor_info_bytes = bytearray()
    for name, dims in tensors:
        enc = name.encode("utf-8")
        tensor_info_bytes.extend(struct.pack("<Q", len(enc)))
        tensor_info_bytes.extend(enc)
        tensor_info_bytes.extend(struct.pack("<I", len(dims)))
        for d in dims:
            tensor_info_bytes.extend(struct.pack("<Q", d))
        tensor_info_bytes.extend(struct.pack("<I", 0))   # dtype Q8_0
        tensor_info_bytes.extend(struct.pack("<Q", 0))   # offset 0

    header = struct.pack(
        "<IIqq",
        0x46554747,     # magic
        3,              # version
        len(tensors),   # tensor_count
        len(kv_writers),  # kv_count
    )
    return header + bytes(body) + bytes(tensor_info_bytes)


# ---------------------------------------------------------------------------
# _parse_gguf_header_bytes tests
# ---------------------------------------------------------------------------

class TestParseGgufHeaderBytes:
    from neuraldraft.ingestors.gguf import _parse_gguf_header_bytes

    def test_kv_arch_string(self):
        from neuraldraft.ingestors.gguf import _parse_gguf_header_bytes
        data = _build_gguf_header(arch="mistral", block_count=32)
        kv, _ = _parse_gguf_header_bytes(data)
        assert kv["general.architecture"] == "mistral"

    def test_kv_block_count(self):
        from neuraldraft.ingestors.gguf import _parse_gguf_header_bytes
        data = _build_gguf_header(arch="llama", block_count=32)
        kv, _ = _parse_gguf_header_bytes(data)
        assert kv["llama.block_count"] == 32

    def test_kv_embedding_length(self):
        from neuraldraft.ingestors.gguf import _parse_gguf_header_bytes
        data = _build_gguf_header(arch="llama", embedding_length=4096)
        kv, _ = _parse_gguf_header_bytes(data)
        assert kv["llama.embedding_length"] == 4096

    def test_tensor_info_parsed(self):
        from neuraldraft.ingestors.gguf import _parse_gguf_header_bytes
        data = _build_gguf_header(
            tensor_names=["token_embd.weight", "blk.0.attn_q.weight"],
            tensor_dims=[(32000, 512), (512, 512)],
        )
        _, tensors = _parse_gguf_header_bytes(data)
        assert tensors[0] == ("token_embd.weight", (32000, 512))
        assert tensors[1] == ("blk.0.attn_q.weight", (512, 512))

    def test_raises_value_error_on_bad_magic(self):
        from neuraldraft.ingestors.gguf import _parse_gguf_header_bytes
        with pytest.raises(ValueError, match="Not a GGUF file"):
            _parse_gguf_header_bytes(b"NOTG" + b"\x00" * 20)

    def test_raises_eoferror_on_truncation(self):
        from neuraldraft.ingestors.gguf import _parse_gguf_header_bytes
        # Only the magic + version (8 bytes) — truncated before kv_count
        with pytest.raises(EOFError):
            _parse_gguf_header_bytes(struct.pack("<II", 0x46554747, 3))

    def test_graceful_partial_tensor_info(self):
        """If tensor info is truncated, the function returns what it could parse."""
        from neuraldraft.ingestors.gguf import _parse_gguf_header_bytes
        # Build a header claiming 10 tensors but providing data for none
        # (tensor_count > 0 but no bytes follow the KV section)
        body = bytearray()
        arch = "llama"
        def wr_str(s: str):
            enc = s.encode()
            body.extend(struct.pack("<Q", len(enc)))
            body.extend(enc)
        def wr_kv_str(k, v):
            wr_str(k); body.extend(struct.pack("<I", 8)); wr_str(v)
        def wr_kv_u32(k, v):
            wr_str(k); body.extend(struct.pack("<I", 4)); body.extend(struct.pack("<I", v))
        wr_kv_str("general.architecture", arch)
        wr_kv_u32(f"{arch}.block_count", 8)
        header = struct.pack("<IIqq", 0x46554747, 3, 999, 2)
        data = header + bytes(body)  # 999 tensors declared, 0 bytes provided
        kv, tensors = _parse_gguf_header_bytes(data)
        assert kv["general.architecture"] == "llama"
        assert tensors == []  # gracefully empty, not an exception


# ---------------------------------------------------------------------------
# from_gguf_url tests
# ---------------------------------------------------------------------------

class TestFromGgufUrl:
    def _fake_response(self, data: bytes) -> MagicMock:
        resp = MagicMock()
        resp.read.return_value = data
        resp.__enter__ = lambda s: s
        resp.__exit__ = MagicMock(return_value=False)
        return resp

    def test_fetches_range_and_returns_graph(self):
        """from_gguf_url parses the GGUF header bytes directly and returns a graph."""
        data = _build_gguf_header(arch="llama", block_count=8, embedding_length=512)
        with patch("urllib.request.urlopen", return_value=self._fake_response(data)) as mock_ul:
            result = from_gguf_url("https://example.com/model.gguf")

        assert "transformer_block" in result
        assert result.get_node("transformer_block").meta["hidden_size"] == 512
        req = mock_ul.call_args[0][0]
        assert req.headers["Range"].startswith("bytes=0-")

    def test_authorization_header_included_when_token_provided(self):
        data = _build_gguf_header()
        with patch("urllib.request.urlopen", return_value=self._fake_response(data)) as mock_ul:
            from_gguf_url("https://example.com/model.gguf", token="hf_abc123")
        req = mock_ul.call_args[0][0]
        assert req.headers.get("Authorization") == "Bearer hf_abc123"

    def test_parses_kv_metadata_into_graph(self):
        """KV metadata (arch, block_count, embedding_length) reaches the graph nodes."""
        data = _build_gguf_header(
            arch="mixtral", block_count=32, embedding_length=4096, head_count=32,
            tensor_names=["token_embd.weight"],
            tensor_dims=[(32000, 4096)],
        )
        with patch("urllib.request.urlopen", return_value=self._fake_response(data)):
            graph = from_gguf_url("https://example.com/model.gguf")

        embed = graph.get_node("embedding")
        block = graph.get_node("transformer_block")
        assert embed.meta["architecture_template"] == "moe"
        assert block.meta["repeat"] == 32
        assert block.meta["hidden_size"] == 4096
        assert block.meta["num_heads"] == 32

    def test_raises_eoferror_on_truncated_data(self):
        """Truncated data (only magic+version) raises EOFError so the caller can retry."""
        truncated = struct.pack("<II", 0x46554747, 3)  # no tensor_count or kv_count
        with patch("urllib.request.urlopen", return_value=self._fake_response(truncated)):
            with pytest.raises(EOFError):
                from_gguf_url("https://example.com/model.gguf")

    def test_no_temp_files_created(self, tmp_path):
        """from_gguf_url must NOT leave any files on disk."""
        import glob
        data = _build_gguf_header()
        with patch("urllib.request.urlopen", return_value=self._fake_response(data)):
            from_gguf_url("https://example.com/model.gguf")
        # No .gguf files in the system temp dir that were modified in the last 5s
        import tempfile, time
        tmp = tempfile.gettempdir()
        recent = [f for f in glob.glob(f"{tmp}/*.gguf") if time.time() - Path(f).stat().st_mtime < 5]
        assert not recent, f"Unexpected temp .gguf files found: {recent}"

    def test_custom_range_bytes_respected(self):
        data = _build_gguf_header()
        with patch("urllib.request.urlopen", return_value=self._fake_response(data)) as mock_ul:
            from_gguf_url("https://example.com/model.gguf", range_bytes=20_971_520)
        req = mock_ul.call_args[0][0]
        assert req.headers["Range"] == "bytes=0-20971519"
