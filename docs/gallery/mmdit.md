# MMDiT — Gallery

6-layer multimodal Diffusion Transformer (Flux/SD3 style). Two independent token streams (image and text) run in parallel columns, joined by cross-attention bridge arrows at each joint block.  
Rendered with the `dark_isometric` preset.

![MMDiT dual-track diagram](img/mmdit_dual_track.svg)

## Code

```python
import neuraldraft as nd
from neuraldraft.layout.templates.mmdit import build_from_params

scene = build_from_params(
    num_joint_layers=6,
    style=nd.styles.get_style("dark_isometric"),
)
viz = nd.Visualizer(style="dark_isometric")
viz.draw_scene(scene)
viz.save("mmdit_dual_track.svg")
```
