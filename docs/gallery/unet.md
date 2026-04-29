# U-Net — Gallery

4-level U-Net with base channel count 64, doubling per level (64 → 128 → 256 → 512 → bottleneck 1024).  
Dashed arrows show skip connections bridging encoder and decoder levels.

![U-Net skip-connection diagram](img/unet_skip.svg)

## Code

```python
import neuraldraft as nd
from neuraldraft.layout.templates.unet import build_from_levels

scene = build_from_levels(
    num_levels=4,
    base_channels=64,
    style=nd.styles.get_style("paper_isometric"),
)
viz = nd.Visualizer(style="paper_isometric")
viz.draw_scene(scene)
viz.save("unet_skip.svg")
```
