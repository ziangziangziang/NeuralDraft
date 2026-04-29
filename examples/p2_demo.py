"""Phase 2 demo: Cylinder, Trapezoid, and Bracket shapes."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from neuraldraft.core.primitives import (
    Bracket, Cuboid, Cylinder, FlowArrow, Scene, Trapezoid,
)
from neuraldraft.core.backends.svg_backend import SvgCanvas
from neuraldraft.core.projection import ProjectionConfig, Projector
from neuraldraft.core.renderer import Renderer

scene = Scene()

# Cylinder as embedding table
scene.add(Cylinder("Embed\nTable", x=1, y=0, z=0.5, r=0.8, h=1.2, id="emb"))

# Trapezoid projection layer (4096 → 1024 dim reduction)
scene.add(Trapezoid("Proj", x=3.5, y=0, z=0, w=2, h_in=1.5, h_out=0.8, d=1, id="proj"))

# Regular cuboid attention block
scene.add(Cuboid("Attn", x=7, y=0, z=0, w=2, h=1, d=1, id="attn"))

# Bracket annotation
scene.add(Bracket("Encoder", x1=7.8, y1=-0.3, z1=-0.3, x2=7.8, y2=1.3, z2=-0.3, offset=25))

# Arrows
scene.add(FlowArrow(src_id="emb", dst_id="proj"))
scene.add(FlowArrow(src_id="proj", dst_id="attn"))

cfg = ProjectionConfig.isometric(scale=60.0, origin_u=450.0, origin_v=300.0)
canvas = SvgCanvas(width=900, height=600)
r = Renderer(canvas, Projector(cfg))
r.render(scene)
bounds = r.compute_scene_bounds(scene)
canvas.set_viewbox(bounds[0], bounds[1], bounds[2] - bounds[0], bounds[3] - bounds[1])

os.makedirs("examples/output", exist_ok=True)
canvas.save("examples/output/p2_demo.svg")
print("Saved examples/output/p2_demo.svg")
