# Quickstart

This page walks you through producing your first diagram in under a minute.

## 1 — Offline config dict (no network / no GPU required)

```python
import neuraldraft as nd

# Provide a HuggingFace-style config dictionary directly
config = {
    "model_type": "llama",
    "num_hidden_layers": 32,
    "hidden_size": 4096,
    "num_attention_heads": 32,
    "vocab_size": 32000,
}

graph = nd.from_config_dict(config)
viz = nd.Visualizer(style="paper_isometric")
viz.draw_macro(graph, abbreviate_layers=True)
path = viz.save("llama_macro.svg")
print("Saved:", path)
```

## 2 — Change the output format

```python
# PDF (requires pycairo, included by default)
viz.save("llama_macro.pdf")

# PNG
viz.save("llama_macro.png")
```

## 3 — Switch style presets

```python
viz = nd.Visualizer(style="dark_isometric")   # slides / posters
viz = nd.Visualizer(style="blueprint")        # technical wireframe
viz = nd.Visualizer(style="minimal_flat")     # blog posts
```

## 4 — Micro (exploded block) view

```python
# Draw the internals of one transformer block
viz = nd.Visualizer(style="paper_isometric")
viz.draw_micro(graph, node_id="transformer_block", pre_ln=True)
viz.save("block_micro.svg")
```

## 5 — Next steps

- [Install extras](install.md) to ingest HuggingFace repos, GGUF files, or live PyTorch models.
- Browse the [Gallery](../gallery/transformer.md) for ready-made examples.
- See the [API reference](../api/index.md) for full parameter documentation.
