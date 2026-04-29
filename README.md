# NeuralDraft

**Publication-quality isometric neural network architecture diagrams — a TikZ alternative.**

NeuralDraft turns model code, GGUF files, or HuggingFace configs into infinitely-scalable SVG,
PDF, or PNG diagrams — no manual coordinate placement required.

## Quickstart

```bash
pip install neuraldraft
```

```python
import neuraldraft as nd

# From HuggingFace (requires neuraldraft[hf])
model = nd.from_huggingface("facebook/opt-125m")
viz = nd.Visualizer(style="paper_isometric")
viz.draw_macro(model, abbreviate_layers=True)
viz.save("opt_structure.svg")
```

## Shape Primitives

All shapes inherit from a common `Shape` ABC providing anchors, bounding boxes, and centroids.

| Shape | Description | Use Case |
|---|---|---|
| `Cuboid` | Axis-aligned 3D box | Standard layers (Attention, MLP, Embed) |
| `Trapezoid` | Tapered block (`h_in` → `h_out`) | Dimensionality-changing layers (projections, pooling) |
| `Cylinder` | Isometric 3D cylinder | Data stores, KV caches, embedding tables |
| `GhostBlock` | Wireframe / translucent box | Skipped or abbreviated repeating blocks |
| `OperatorNode` | Billboarded 2D circle with symbol | Junction operators: ⊕ sum, ⊗ multiply, ∥ concat |
| `CompoundBlock` | Container grouping child primitives | Multi-part modules (e.g. full Transformer block) |
| `Stack` | Visually abbreviated repeated blocks | `× N` layer stacks with ghost offsets |
| `Bracket` | Screen-space grouping annotation | Section labels like "Encoder × 32" |
| `FlowArrow` | Directed arrow between primitives | Data flow, skip connections |
| `TextAnnotation` | Flat text note at a 3D anchor | Captions, count labels, callouts |

## Supported Architectures

| Architecture | Template | Key Visual |
|---|---|---|
| Transformer (LLaMA, GPT-2, BERT) | `transformer` | Stacked blocks `× N` |
| MMDiT (Flux, SD3) | `mmdit` | Dual-track + bridge arrows |
| VAE | `vae` | Funnel (wide → narrow → wide) |
| U-Net | `unet` | U-shape + dashed skip arrows |
| MoE (Mixtral, DBRX) | `moe` | Router fan-out → top-k experts |
| DeepSeek V3 | `deepseek_v3` | MLA + shared/routed MoE experts |
| Qwen VL | `qwen_vl` | ViT encoder + concat → LLM decoder |

## Viewing Angle

NeuralDraft supports two projection modes, each with configurable viewer side:

| Projection | Description |
|---|---|
| `isometric` (default) | True isometric at 30°, uniform scale on all axes |
| `cabinet` | Cabinet oblique at 45°, depth axis foreshortened by 0.5× |

The `view_side` parameter controls which face of the blocks faces the viewer:

```python
# Left-facing view (default)
viz = nd.Visualizer(style="paper_isometric", view_side="left")

# Right-facing view (mirrored)
viz = nd.Visualizer(style="paper_isometric", view_side="right")
```

## Style Presets

| Preset | Best For |
|---|---|
| `paper_isometric` | Academic papers, white background |
| `dark_isometric` | Slides, posters |
| `blueprint` | Technical deep-dives |
| `minimal_flat` | Blog posts |

## Development Status

See [TODO.md](TODO.md) for the full development roadmap. 191 tests passing.

## License

MIT
