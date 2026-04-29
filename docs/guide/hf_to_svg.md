# HuggingFace Repo → SVG

Requires `neuraldraft[hf]`:

```bash
pip install "neuraldraft[hf]"
```

## Public repo (no token needed)

```python
import neuraldraft as nd

graph = nd.from_huggingface("meta-llama/Llama-2-7b-hf")

viz = nd.Visualizer(style="paper_isometric")
viz.draw_macro(graph, abbreviate_layers=True)
viz.save("llama2_macro.svg")
```

## Gated repo (token required)

```python
import neuraldraft as nd

graph = nd.from_huggingface(
    "meta-llama/Meta-Llama-3-8B",
    token="hf_your_token_here",   # or set HF_TOKEN env var
)

viz = nd.Visualizer(style="dark_isometric")
viz.draw_macro(graph, abbreviate_layers=True)
viz.save("llama3_dark.svg")
```

## Offline: use a local `config.json`

No network access required — pass the config dict directly:

```python
import json
import neuraldraft as nd

with open("path/to/config.json") as f:
    config = json.load(f)

graph = nd.from_config_dict(config)
viz = nd.Visualizer(style="paper_isometric")
viz.draw_macro(graph, abbreviate_layers=True)
viz.save("local_model.svg")
```

## Supported `model_type` values

NeuralDraft recognises 20+ model types from `config.json`, including:
`llama`, `mistral`, `falcon`, `gpt2`, `gpt_neox`, `opt`, `bloom`, `t5`, `bart`, `bert`, `roberta`, `xlm-roberta`, `deberta`, `electra`, `phi`, `gemma`, `stablelm`, `qwen2`, `mpt`, `rwkv`.

Unknown model types fall back to a generic transformer template.
