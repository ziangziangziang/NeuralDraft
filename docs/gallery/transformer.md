# Transformer — Gallery

GPT-2 style decoder-only transformer, 12 layers, 768 hidden, 12 attention heads.  
Rendered with the `paper_isometric` preset, macro layout, repeated blocks abbreviated as `× 12`.

![Transformer macro diagram](img/transformer_macro.svg)

## Code

```python
import neuraldraft as nd

config = {
    "model_type": "gpt2",
    "num_hidden_layers": 12,
    "hidden_size": 768,
    "num_attention_heads": 12,
    "vocab_size": 50257,
}

graph = nd.from_config_dict(config)
viz = nd.Visualizer(style="paper_isometric")
viz.draw_macro(graph, abbreviate_layers=True)
viz.save("transformer_macro.svg")
```
