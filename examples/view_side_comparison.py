"""Example: Left-viewer vs right-viewer isometric comparison.

Renders the same 4-layer transformer scene twice using both viewer positions.

View-direction derivation (V = Row1 × Row2 of the projection matrix):

  Viewer upper-LEFT  (z_u_sign=+1, z→lower-right on screen):
    V_x = +cos30 → screen in +x → viewer on −x (LEFT) side.
    Visible faces: TOP + LEFT + FRONT
    API: ProjectionConfig.isometric()  /  Visualizer(view_side="left")  [default]

  Viewer upper-RIGHT (z_u_sign=−1, z→lower-left on screen):
    V_x = −cos30 → screen in −x → viewer on +x (RIGHT) side.
    Visible faces: TOP + RIGHT + FRONT
    API: ProjectionConfig.isometric_right()  /  Visualizer(view_side="right")

Output: examples/output/view_left.svg, examples/output/view_right.svg

Usage:
    python examples/view_side_comparison.py
"""

import os

from neuraldraft.ingestors.hf_config import from_config_dict
from neuraldraft.core.backends.svg_backend import SvgCanvas
from neuraldraft.core.projection import ProjectionConfig, Projector
from neuraldraft.core.renderer import Renderer
from neuraldraft.layout.templates.transformer import build
from neuraldraft.styles.base import get_style

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Build scene from a compact 4-layer GPT-2-style config ────────────────────
style = get_style("paper_isometric")
graph = from_config_dict({
    "model_type": "gpt2",
    "n_layer": 4,
    "n_embd": 256,
    "n_head": 4,
    "vocab_size": 10000,
})
scene = build(graph, style)

# ── Shared canvas geometry ────────────────────────────────────────────────────
W, H = 1100, 500
SCALE = 60.0
ORIGIN_U = W / 2
ORIGIN_V = H / 2

# ── Left viewer (z_u_sign=+1, z→lower-right): TOP + LEFT + FRONT ─────────────
canvas_left = SvgCanvas(width=W, height=H)
proj_left = Projector(ProjectionConfig.isometric(scale=SCALE, origin_u=ORIGIN_U, origin_v=ORIGIN_V))
Renderer(canvas_left, proj_left).render(scene)
path_left = os.path.join(OUTPUT_DIR, "view_left.svg")
canvas_left.save(path_left)
print(f"Saved (viewer upper-LEFT,  z→lower-right, faces: top+LEFT+front):  {path_left}")

# ── Right viewer (z_u_sign=−1, z→lower-left): TOP + RIGHT + FRONT ────────────
canvas_right = SvgCanvas(width=W, height=H)
proj_right = Projector(ProjectionConfig.isometric_right(scale=SCALE, origin_u=ORIGIN_U, origin_v=ORIGIN_V))
Renderer(canvas_right, proj_right).render(scene)
path_right = os.path.join(OUTPUT_DIR, "view_right.svg")
canvas_right.save(path_right)
print(f"Saved (viewer upper-RIGHT, z→lower-left,  faces: top+RIGHT+front): {path_right}")

# ── Via the high-level Visualizer API (view_side param) ───────────────────────
import neuraldraft as nd

for side in ("left", "right"):
    viz = nd.Visualizer(style="paper_isometric", view_side=side, canvas_width=W, canvas_height=H)
    viz.draw_macro(graph, abbreviate_layers=True, template="transformer")
    path = os.path.join(OUTPUT_DIR, f"visualizer_{side}.svg")
    viz.save(path)
    print(f"Saved (Visualizer view_side={side!r}): {path}")
