# Skill API

The `skill` module exposes NeuralDraft as a JSON-schema-compatible agent tool, suitable for use with OpenAI function calling, LangChain tools, or any framework that consumes JSON Schema.

::: neuraldraft.skill.run_skill

## Tool Schema

```python
from neuraldraft.skill import NEURALDRAFT_TOOL_SCHEMA
```

::: neuraldraft.skill.NEURALDRAFT_TOOL_SCHEMA

### Parameters

| Name | Type | Required | Description |
|---|---|---|---|
| `source_type` | string | ✅ | One of `hf`, `gguf`, `safetensors`, `pytorch`, `config_dict` |
| `source` | string/object | ✅ | Repo ID, file path, or raw config dict |
| `output_path` | string | ✅ | Destination file: `.svg`, `.pdf`, or `.png` |
| `style` | string | — | `paper_isometric` (default), `dark_isometric`, `blueprint`, `minimal_flat` |
| `layout` | string | — | `macro` (default) or `micro` |
| `template` | string | — | Auto-detected; override with `transformer`, `vae`, `unet`, `moe`, `mmdit` |

### Return Value

```python
# success
{
    "status": "ok",
    "output_path": "/abs/path/to/diagram.svg",
    "summary": "Rendered transformer (32 layers) → /abs/path/to/diagram.svg"
}

# failure
{
    "status": "error",
    "error": "unsupported source_type: foo"
}
```
