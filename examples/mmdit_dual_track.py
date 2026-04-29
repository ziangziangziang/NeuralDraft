"""Example: MMDiT dual-track diagram (Flux / SD3 style).

Usage:
    pip install neuraldraft
    python examples/mmdit_dual_track.py
"""

from neuraldraft.layout.templates.mmdit import build_from_params
from neuraldraft.styles.base import get_style
from neuraldraft.core.backends.svg_backend import SvgCanvas
from neuraldraft.core.projection import ProjectionConfig, Projector
from neuraldraft.core.renderer import Renderer

style = get_style("dark_isometric")
scene = build_from_params(num_joint_layers=6, style=style)

canvas = SvgCanvas(width=900, height=900)
projector = Projector(ProjectionConfig.isometric(scale=55, origin_u=450, origin_v=120))
renderer = Renderer(canvas, projector)
renderer.render(scene)
canvas.save("mmdit_dual_track.svg")
print("Saved: mmdit_dual_track.svg")
