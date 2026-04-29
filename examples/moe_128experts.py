"""Render 128-expert abbreviated MoE diagram."""
from neuraldraft.layout.templates.moe import build_from_params
from neuraldraft.styles.base import get_style
from neuraldraft.core.backends.svg_backend import SvgCanvas
from neuraldraft.core.projection import ProjectionConfig, Projector
from neuraldraft.core.renderer import Renderer
from neuraldraft.core.primitives import GhostBlock, TextAnnotation

style = get_style("paper_isometric")
scene = build_from_params(num_experts=128, top_k=2, style=style, hidden_size=4096)

print("=== scene primitives ===")
for p in scene.primitives:
    pid = getattr(p, "id", None)
    lbl = getattr(p, "label", getattr(p, "text", ""))
    print(f"  {type(p).__name__:16}  id={str(pid):25}  label={repr(lbl)[:50]}")

canvas = SvgCanvas(width=1400, height=500)
proj = Projector(ProjectionConfig.isometric(scale=55, origin_u=120, origin_v=280))
Renderer(canvas, proj).render(scene)
canvas.save("moe_128experts.svg")
print("Saved moe_128experts.svg")
