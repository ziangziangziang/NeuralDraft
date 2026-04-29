"""Example: Transformer macro diagram (offline, no HF network access needed).

Builds the graph manually from config-dict data to demonstrate the full
pipeline without requiring a HuggingFace token.

Usage:
    pip install neuraldraft
    python examples/transformer_macro.py
"""

from neuraldraft.ingestors.hf_config import from_config_dict
import neuraldraft as nd

# Build from a GPT-2-style config dict (no network required)
graph = from_config_dict({
    "model_type": "gpt2",
    "n_layer": 12,
    "n_embd": 768,
    "n_head": 12,
    "vocab_size": 50257,
})

viz = nd.Visualizer(style="paper_isometric")
viz.draw_macro(graph, abbreviate_layers=True, template="transformer")
output = viz.save("transformer_macro.svg")
print(f"Saved: {output}")
