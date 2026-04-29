"""Example: LLaMA-2 macro architecture diagram via HuggingFace ingestor.

Prerequisites:
    pip install neuraldraft[hf]
    # Requires HF token for gated model; or use an open model:
    # e.g. "facebook/opt-125m" (no token needed)

Usage:
    python examples/llama2_macro.py
"""

import neuraldraft as nd

# Load model structure from HuggingFace Hub.
# Replace with any open model if you don't have a LLaMA access token.
model = nd.from_huggingface("facebook/opt-125m")

# Create a Visualizer with paper-style isometric rendering
viz = nd.Visualizer(style="paper_isometric")

# Generate macro end-to-end view with automatic layer abbreviation
viz.draw_macro(model, abbreviate_layers=True)

# Save to SVG
output = viz.save("llama2_macro.svg")
print(f"Saved: {output}")
