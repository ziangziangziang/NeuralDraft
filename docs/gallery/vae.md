# VAE — Gallery

Variational autoencoder with encoder dims `[512, 256, 128]`, latent dim `32`, mirrored decoder.  
Rendered with `paper_isometric`, block widths proportional to channel count.

![VAE funnel diagram](img/vae_funnel.svg)

## Code

```python
import neuraldraft as nd
from neuraldraft.layout.templates.vae import build_from_dims

scene = build_from_dims(
    encoder_dims=[512, 256, 128],
    latent_dim=32,
    style=nd.styles.get_style("paper_isometric"),
)
viz = nd.Visualizer(style="paper_isometric")
viz.draw_scene(scene)
viz.save("vae_funnel.svg")
```
