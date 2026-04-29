"""Example: VAE funnel architecture diagram.

Usage:
    pip install neuraldraft
    python examples/vae_funnel.py
"""

import neuraldraft as nd
from neuraldraft.layout.templates.vae import build_from_dims
from neuraldraft.styles.base import get_style

style = get_style("paper_isometric")

# Manually specify encoder/decoder dimensions
scene = build_from_dims(
    encoder_dims=[512, 256, 128],
    latent_dim=64,
    style=style,
    decoder_dims=[128, 256, 512],
)

from neuraldraft.core.backends.svg_backend import SvgCanvas
from neuraldraft.core.projection import ProjectionConfig, Projector
from neuraldraft.core.renderer import Renderer

canvas = SvgCanvas(width=700, height=900)
projector = Projector(ProjectionConfig.isometric(scale=70, origin_u=350, origin_v=100))
renderer = Renderer(canvas, projector)
renderer.render(scene)
output = canvas.save("vae_funnel.svg") or "vae_funnel.svg"
canvas.save("vae_funnel.svg")
print("Saved: vae_funnel.svg")
