# Installation

## Requirements

- Python 3.9+
- `drawsvg` and `pycairo` (installed automatically with core package)

## Core install

```bash
pip install neuraldraft
```

## Optional extras

| Extra | Installs | Use when… |
|---|---|---|
| `neuraldraft[hf]` | `transformers`, `huggingface_hub`, `gguf`, `safetensors` | Ingesting HuggingFace repos and GGUF / safetensors files |
| `neuraldraft[torch]` | `torch` | Ingesting PyTorch `nn.Module` |
| `neuraldraft[all]` | all of the above | Full feature set |
| `neuraldraft[dev]` | `pytest`, `mkdocs-material` | Contributing / building docs |

## Install all extras

```bash
pip install "neuraldraft[all]"
```

## Development install (editable)

```bash
git clone https://github.com/your-org/neuraldraft.git
cd neuraldraft
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/   # should show 108 passed
```

## Verify installation

```python
import neuraldraft as nd
print(nd.__version__)   # 0.1.0
```
