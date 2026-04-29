# PyTorch Model → PDF

Requires `neuraldraft[torch]`:

```bash
pip install "neuraldraft[torch]"
```

## From an `nn.Module`

```python
import torch
import torch.nn as nn
import neuraldraft as nd

class MyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 512)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(512, 10)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

model = MyMLP()
graph = nd.from_pytorch(model)

viz = nd.Visualizer(style="paper_isometric")
viz.draw_macro(graph)
viz.save("mlp.pdf")   # PDF via pycairo — perfect for LaTeX inclusion
```

## Transformer example

```python
from transformers import AutoModelForCausalLM
import neuraldraft as nd

model = AutoModelForCausalLM.from_pretrained("gpt2")
graph = nd.from_pytorch(model)

viz = nd.Visualizer(style="paper_isometric")
viz.draw_macro(graph, abbreviate_layers=True)
viz.save("gpt2_pytorch.pdf")
```

## Notes

- NeuralDraft first attempts `torch.fx.symbolic_trace` for exact dataflow.
- If tracing fails (dynamic control flow, custom ops), it falls back to `named_modules()` traversal.
- No dummy inputs are required — the ingestor is shape-agnostic.
- Weights are never loaded or accessed; only module types and hyperparameters are read.
