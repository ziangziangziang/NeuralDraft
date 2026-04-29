# Mixture-of-Experts — Gallery

8-expert MoE layer, top-2 routing. Active experts are solid blocks; inactive experts are translucent ghost blocks.

![MoE routing diagram](img/moe_routing.svg)

## Code

```python
import neuraldraft as nd
from neuraldraft.layout.templates.moe import build_from_params

scene = build_from_params(
    num_experts=8,
    top_k=2,
    style=nd.styles.get_style("paper_isometric"),
)
viz = nd.Visualizer(style="paper_isometric")
viz.draw_scene(scene)
viz.save("moe_routing.svg")
```
