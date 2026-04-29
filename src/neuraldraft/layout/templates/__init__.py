"""NeuralDraft layout templates.

Individual templates are intentionally imported lazily by
``neuraldraft.api``.  This module exposes the supported template names for
callers that want to inspect available renderers.
"""

SUPPORTED_TEMPLATES = (
    "transformer",
    "moe",
    "deepseek_v3",
    "hybrid_moe",
    "encoder_decoder",
    "qwen_vl",
    "mmdit",
    "dit",
    "unet",
    "vae",
    "video_diffusion",
    "ssm_hybrid",
)

__all__ = ["SUPPORTED_TEMPLATES"]
