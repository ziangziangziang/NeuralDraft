"""Example: U-Net architecture diagram with skip connections.

Usage:
    pip install neuraldraft
    python examples/unet_skip.py
"""

from neuraldraft.layout.templates.unet import build_from_levels
from neuraldraft.styles.base import get_style
from neuraldraft.core.backends.svg_backend import SvgCanvas
from neuraldraft.core.projection import ProjectionConfig, Projector
from neuraldraft.core.renderer import Renderer

style = get_style("paper_isometric")
scene = build_from_levels(num_levels=4, base_channels=64, style=style)

canvas = SvgCanvas(width=1100, height=700)
projector = Projector(ProjectionConfig.isometric(scale=55, origin_u=550, origin_v=400))
renderer = Renderer(canvas, projector)
renderer.render(scene)
canvas.save("unet_skip.svg")
print("Saved: unet_skip.svg")
