"""Example: Mixture-of-Experts router fan-out diagram.

Layout: left-to-right computation flow.
  Input → Router → [8 experts fanned vertically, top-2 active] → ⊕ → Output

Arrows use Manhattan (axis-aligned) routing.
Active experts are solid; inactive experts are ghost (wireframe) blocks.
The aggregation junction is a billboarded ⊕ OperatorNode circle.

Usage:
    pip install neuraldraft
    python examples/moe_routing.py
"""

from neuraldraft.layout.templates.moe import build_from_params
from neuraldraft.styles.base import get_style
from neuraldraft.core.backends.svg_backend import SvgCanvas
from neuraldraft.core.projection import ProjectionConfig, Projector
from neuraldraft.core.renderer import Renderer

style = get_style("paper_isometric")

# 8 experts, top-2 routing (Mixtral-style)
scene = build_from_params(num_experts=8, top_k=2, style=style, hidden_size=4096)

# Wide canvas for left-to-right layout; origin shifted to centre-left
canvas = SvgCanvas(width=1400, height=800)
projector = Projector(ProjectionConfig.isometric(scale=55, origin_u=120, origin_v=420))
renderer = Renderer(canvas, projector)
renderer.render(scene)
canvas.save("moe_routing.svg")
print("Saved: moe_routing.svg")
