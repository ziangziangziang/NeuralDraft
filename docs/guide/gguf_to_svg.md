# GGUF → SVG

Requires `neuraldraft[hf]`:

```bash
pip install "neuraldraft[hf]"
```

## From a GGUF file

```python
import neuraldraft as nd

# Any GGUF file downloaded from HuggingFace or llama.cpp
graph = nd.from_gguf("llama-2-7b-chat.Q4_K_M.gguf")

viz = nd.Visualizer(style="blueprint")
viz.draw_macro(graph, abbreviate_layers=True)
viz.save("llama2_gguf.svg")
```

## From a safetensors file

```python
graph = nd.from_safetensors("model.safetensors")

viz = nd.Visualizer(style="paper_isometric")
viz.draw_macro(graph, abbreviate_layers=True)
viz.save("model_safetensors.svg")
```

## How it works

NeuralDraft reads the tensor key names (e.g. `blk.0.attn_k.weight`) without loading any weights into memory. It infers:

- Number of transformer layers from the highest `blk.N` index.
- Attention, MLP, norm, embedding, and output nodes from key suffixes.
- `hidden_size` / `intermediate_size` from tensor shape metadata when available.

This works entirely offline and uses < 50 MB of RAM regardless of model size.
