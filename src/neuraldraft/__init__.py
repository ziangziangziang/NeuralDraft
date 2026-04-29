"""
NeuralDraft — Publication-quality isometric neural network architecture diagrams.

Quick start::

    import neuraldraft as nd

    model = nd.from_huggingface("meta-llama/Llama-2-7b-hf")
    viz = nd.Visualizer(style="paper_isometric")
    viz.draw_macro(model, abbreviate_layers=True)
    viz.save("llama2_structure.svg")
"""

from neuraldraft._version import __version__
from neuraldraft.api import Visualizer
from neuraldraft.structure import build_architecture, build_structure
from neuraldraft.core.primitives import (
    Bracket,
    CompoundBlock,
    Cuboid,
    Cylinder,
    FlowArrow,
    GhostBlock,
    Shape,
    Stack,
    Trapezoid,
)

# Ingestors — these may raise ImportError if optional deps are missing.
# Import lazily so the package still loads without torch/transformers installed.
def from_huggingface(repo_id: str, token: str | None = None):
    """Load model structure from a HuggingFace Hub repo (requires `neuraldraft[hf]`)."""
    from neuraldraft.ingestors.hf_config import from_huggingface as _impl
    return _impl(repo_id, token=token)


def from_gguf(path: str):
    """Load model structure from a GGUF file (requires `neuraldraft[hf]`)."""
    from neuraldraft.ingestors.gguf import from_gguf as _impl
    return _impl(path)


def from_safetensors(path: str):
    """Load model structure from a safetensors file (requires `neuraldraft[hf]`)."""
    from neuraldraft.ingestors.gguf import from_safetensors as _impl
    return _impl(path)


def from_huggingface_gguf(
    repo_id: str,
    filename: str | None = None,
    token: str | None = None,
    max_range_bytes: int = 64 * 1024 * 1024,
):
    """Load model structure from a HF-hosted GGUF file via HTTP Range request (requires `neuraldraft[hf]`)."""
    from neuraldraft.ingestors.gguf import from_huggingface_gguf as _impl
    return _impl(repo_id, filename=filename, token=token, max_range_bytes=max_range_bytes)


def from_pytorch(model):
    """Load model structure from a `torch.nn.Module` (requires `neuraldraft[torch]`)."""
    from neuraldraft.ingestors.pytorch_fx import from_pytorch as _impl
    return _impl(model)


def from_diffusers(repo_id: str, token: str | None = None):
    """Load model structure from a diffusers Hub repo (requires `neuraldraft[hf]`).

    Supports DiT, PixArt-α/Σ, Flux, SD3, UNet2DConditionModel, and AutoencoderKL.
    """
    from neuraldraft.ingestors.diffusers_config import from_diffusers as _impl
    return _impl(repo_id, token=token)


__all__ = [
    "__version__",
    "Visualizer",
    "build_architecture",
    "build_structure",
    "Cuboid",
    "FlowArrow",
    "GhostBlock",
    "Stack",
    "from_huggingface",
    "from_gguf",
    "from_safetensors",
    "from_huggingface_gguf",
    "from_pytorch",
    "from_diffusers",
]
