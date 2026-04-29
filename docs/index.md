# NeuralDraft

**Publication-quality isometric neural network architecture diagrams — a TikZ alternative.**

NeuralDraft converts model code, GGUF files, or HuggingFace configs into infinitely-scalable SVG, PDF, or PNG diagrams — no manual coordinate placement required.

---

## Installation

```bash
# Core (SVG + Cairo backends only)
pip install neuraldraft

# HuggingFace, GGUF, and safetensors ingestors
pip install "neuraldraft[hf]"

# With PyTorch FX ingestor
pip install "neuraldraft[torch]"

# Everything
pip install "neuraldraft[all]"
```

---

## Quickstart

```python
import neuraldraft as nd

# --- From a HuggingFace repo (requires neuraldraft[hf]) ---
model = nd.from_huggingface("meta-llama/Llama-2-7b-hf")
viz = nd.Visualizer(style="paper_isometric")
viz.draw_macro(model, abbreviate_layers=True)
viz.save("llama2.svg")

# --- From a GGUF file (requires neuraldraft[hf]) ---
model = nd.from_gguf("mistral-7b-instruct.Q4_K_M.gguf")
nd.Visualizer(style="dark_isometric").draw_macro(model).save("mistral.pdf")

# --- From a PyTorch module (requires neuraldraft[torch]) ---
import torch.nn as nn
model = nd.from_pytorch(nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 10)))
nd.Visualizer().draw_macro(model, abbreviate_layers=False).save("mlp.svg")

# --- Manual VAE funnel ---
from neuraldraft.layout.templates.vae import build_from_dims
from neuraldraft.styles.base import get_style
scene = build_from_dims([512, 256, 128], latent_dim=64, style=get_style("paper_isometric"))
```

---

## Style Presets

| Preset | Best For |
|---|---|
| `paper_isometric` | Academic papers, white background |
| `dark_isometric` | Slides, posters, dark backgrounds |
| `blueprint` | Technical deep-dives, wireframe aesthetic |
| `minimal_flat` | Blog posts, simple overviews |

---

## Supported Architectures (V1.0)

| Architecture | Template key | Key Visual |
|---|---|---|
| Transformer (LLaMA, GPT-2, BERT…) | `transformer` | Stacked blocks `× N` |
| MMDiT (Flux, SD3) | `mmdit` | Dual-track + horizontal bridge arrows |
| VAE | `vae` | Funnel (wide → narrow → wide) |
| U-Net | `unet` | U-shape + dashed skip arrows |
| MoE (Mixtral, DBRX) | `moe` | Router fan-out → top-k experts |
