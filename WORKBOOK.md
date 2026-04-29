# NeuralDraft — Development Workbook

> **Purpose:** Single source of truth for any new agent session to continue development.
> **Status Key:** `[ ]` not started · `[~]` in progress · `[x]` done

---

## I. Project Summary

**NeuralDraft v0.1.0** — Publication-quality isometric neural network architecture diagrams. A TikZ alternative.

**Input:** HuggingFace configs, GGUF headers, PyTorch FX traces, diffusers configs.

**Output:** SVG, PDF, PNG diagrams via dual backends (drawsvg SVG, pycairo PDF/PNG).

**Pipeline:** Ingestors → LogicalGraph → Layout Engine → Scene → Projection → Renderer → Canvas → File.

### Core Stats

- **321** tests passing, 0 failures.
- **8** architecture templates (transformer, DiT, VAE, UNet, MMDiT, MoE, DeepSeek V3, Qwen VL).
- **4** ingestors (HF config, GGUF/safetensors, PyTorch FX, diffusers).
- **2** backends (SVG via drawsvg, Cairo PDF/PNG via pycairo).
- **4** style presets (paper_isometric, dark_isometric, blueprint, minimal_flat).

### Architecture Layers

```
Layer 1 — Ingestors:    hf_config, gguf, pytorch_fx, diffusers_config  → LogicalGraph
Layer 2 — Graph:        Node, Edge, NodeType, LogicalGraph, AbbreviatedStack
Layer 3 — Layout:       folding, macro, micro, block_design, abbreviation, templates/
Layer 4 — Primitives:   Scene, Cuboid, Trapezoid, GhostBlock, Stack, OperatorNode,
                        CompoundBlock, Cylinder, TextAnnotation, Bracket, FlowArrow
Layer 5 — Projection:   Projector, ProjectionConfig (isometric, cabinet)
Layer 6 — Renderer:     depth-sort, paint blocks, draw operators, draw annotations/brackets
Layer 7 — Canvas:       SvgCanvas (SVG), CairoCanvas (PDF/PNG)
```

---

## II. Code Review — Strengths

1. **Well-architected layered design** — Clean separation: ingestors → graph → layout → scene → projection → renderer → canvas → file.
2. **Clean ABCs** — `Shape`, `Canvas`, proper separation of concerns.
3. **Comprehensive test suite** — 321 tests covering projection, primitives, backends, templates, layouts, ingestors, and API.
4. **GGUF HTTP Range parsing** — Memory-efficient header-only parsing without loading full files.
5. **Manhattan arrow routing** — Maintains isometric illusion while producing clean horizontal/vertical screen-space segments.
6. **CompoundBlock + abbreviation utility** — Reusable abstractions that simplify new templates.
7. **Silhouette clamping** — Arrow endpoints snap to shape outline boundaries.
8. **Template registry pattern** — Makes adding new architectures clean.
9. **Two-pass auto-sizing** — Null render → measure → sized render. Elegant.
10. **Painter's algorithm interleaving** — Arrows drawn between blocks for correct layering.

---

## III. Code Review — Weaknesses

| Area | Issue | Severity |
|------|-------|----------|
| All templates | `palette[N] if len(palette) > N else "fallback"` repeated ~60 times | Low |
| `hf_config.py` | Bare `except Exception` in duck-typed fallback | Medium |
| Magic numbers | Scatter layout constants (`_X_SPACING`, `_Y_STEP_LG`, etc.) without documentation | Low |
| `Trapezoid`/`Cylinder` | Defined but underutilized in templates | Low |
| `templates/__init__.py` | Empty — no re-exports | Low |
| Examples | Mix high-level `Visualizer` API and low-level `Renderer`/`SvgCanvas` | Low |
| Type annotations | Missing on internal helpers (`_add_expert_ghosts`, etc.) | Low |

**Current status:** `palette()` helper added to `styles/base.py` and re-exported in `styles/__init__.py`.
All template and layout files still need to be updated to use the new `palette()` helper.

---

## IV. Build Tasks

### P5 — Code Quality Cleanup (Foundation)

#### P5.4 — Palette Helper Consolidation
**Status:** `[~]` in progress — `palette()` added to `styles/base.py`, but all consumer files still need updating.

**Problem:**
`palette[N] if len(palette) > N else "fallback"` repeated ~60 times across all 8 templates and layout files.

**Solution:**
`palette()` now in `styles/base.py`:
```python
def palette(palette: list[str], idx: int, fallback: str) -> str:
    """Safely retrieve color at *idx* from *palette*, or return *fallback*."""
    return palette[idx] if len(palette) > idx else fallback
```

**Files that need updating to use the new `from neuraldraft.styles.base import palette` and replace every `palette[N] if len(palette) > N else "fallback"` with `palette(palette, N, "fallback")`:

- `src/neuraldraft/layout/templates/transformer.py`
- `src/neuraldraft/layout/templates/dit.py`
- `src/neuraldraft/layout/templates/vae.py`
- `src/neuraldraft/layout/templates/unet.py`
- `src/neuraldraft/layout/templates/mmdit.py`
- `src/neuraldraft/layout/templates/moe.py`
- `src/neuraldraft/layout/templates/deepseek_v3.py`
- `src/neuraldraft/layout/templates/qwen_vl.py`
- `src/neuraldraft/layout/macro.py`
- `src/neuraldraft/layout/micro.py`
- `src/neuraldraft/layout/block_design.py`

#### P5.3 — templates/__init__.py Re-exports
**Status:** `[ ]` not started

**Problem:** `templates/__init__.py` is empty stub. No re-exports.

**Fix:** Add re-exports of `build` and `build_from_params` from each template.

#### P5.1 — Type Annotations on Internal Helpers
**Status:** `[ ]` not started

**Problem:** Many internal helpers lack type annotations, especially in templates and layout files.

**Fix:** Add type annotations to:
- `transformer.py` — `_fmt_params`, `build`
- `dit.py` — `_spec`, `_build_scene`, `_h_for_node`
- `micro.py` — `_transformer_block`, `_spec`, `_arrow`
- `block_design.py` — `_add_expert_ghosts`, `_module_color`, `_mk_style`, `_op_node`, `_arrow`

#### P5.2 — Magic Number Documentation
**Status:** `[ ]` not started

**Problem:** Scatter layout constants (`_X_SPACING`, `_Y_STEP_LG`, `_Y_STEP_SM`, `_QKV_D`, `_QKV_Z`, `_FFN_D`, `_FFN_Z`, etc.) have no documentation explaining their visual purpose.

**Fix:** Add inline comments explaining the visual purpose of each constant. Optionally centralize in a layout constants module.

---

### P1 — Template Quality Improvements

#### P1.1 — Dimension Labels on Macro Blocks
**Status:** `[ ]` not started

**Problem:** Only `micro.py` and `block_design.py` show `d_model`, `d_ff`, param count as `xlabel`/`ylabel`/`zlabel`. Macro templates show only block names.

**Fix:** Propagate dimension labels to all 8 templates' `build_from_params` functions. Use `xlabel`/`ylabel`/`zlabel` attributes on Cuboid for d_model, d_ff, param count.

#### P1.2 — Depth-Layer Data Flow in Templates
**Status:** `[ ]` not started

**Problem:** Most templates lay out everything flat in z-space. Only `micro.py` uses z-lanes for parallel branches.

**Fix:** Add z-axis depth per "lane" in all templates. Parallel branches sit at different z depths (like micro.py does with Q/K/V z-lanes). This makes the 3D effect meaningful, not just cosmetic.

#### P1.3 — Skip Connection Overlay in Transformer/MoE Templates
**Status:** `[ ]` not started

**Problem:** `unet.py` has skip arrows, but `transformer.py` and `moe.py` macro views don't show residual connections.

**Fix:** Add dashed skip arrows bypassing stacked blocks in transformer and MoE templates. Use `FlowArrow(routing="under", is_skip=True)`.

---

### P2 — New Architecture Templates

#### P2.1 — FLORENCE-2 Template
**Status:** `[ ]` not started

**What:** Detection/segmentation model visual template.

**Visual:** Shared encoder (ConvNeXt) multiple task heads (bbox, segmentation, caption, open vocabulary) fanning out.

**Design:** `CompoundBlock` for encoder head + multiple `FlowArrow` branches.

**File:** `src/neuraldraft/layout/templates/florence2.py`

**Registration:** Add `florence2` to `api.py` `_TEMPLATE_REGISTRY`.

**Tests:** `tests/layout/test_templates.py` — add FLORENCE-2 build tests.

#### P2.2 — Llama 4 Hybrid (MoE + Dense) Template
**Status:** `[ ]` not started

**What:** Mixed dense and MoE layers visual template.

**Visual:** Alternating colored stacks where MoE blocks show expert fan-out and dense blocks show attention/MLP sublayers.

**Design:** Use `Bracket` annotations for "dense region" vs "MoE region".

**File:** `src/neuraldraft/layout/templates/llama4_hybrid.py`

**Registration:** Add `llama4_hybrid` to `api.py` `_TEMPLATE_REGISTRY`.

**Tests:** `tests/layout/test_templates.py` — add Llama 4 hybrid build tests.

#### P2.3 — Video Diffusion Template (Sora-like / LTX-Video)
**Status:** `[ ]` not started

**What:** Temporal attention + spatial attention visual template.

**Visual:** Triple-axis layout showing temporal head columns branching off per block, similar to how Q/K/V z-lanes work but with explicit temporal vs spatial labels.

**Design:** Use z-axis for temporal vs spatial temporal separation. Color-coding for different attention types.

**File:** `src/neuraldraft/layout/templates/video_diffusion.py`

**Registration:** Add `video_diffusion` to `api.py` `_TEMPLATE_REGISTRY`.

**Tests:** `tests/layout/test_templates.py` — add video diffusion build tests.

#### P2.4 — Encoder-Decoder Macro Template
**Status:** `[ ]` not started

**What:** T5, BART, mBART encoder-decoder visual template.

**Visual:** Encoder column stacks down, arrow bridge to decoder column stacks up, cross-attention bridges at each decoder layer.

**Design:** Encoder left, decoder right, cross-attn bridges between them.

**File:** `src/neuraldraft/layout/templates/encoder_decoder.py`

**Registration:** Add `encoder_decoder` to `api.py` `_TEMPLATE_REGISTRY`.

**Tests:** `tests/layout/test_templates.py` — add encoder-decoder build tests.

---

### P3 — Dynamic Parameter Scaling

#### P3.1 — Layout-Aware Auto-Sizing
**Status:** `[ ]` not started

**What:** Add `fit_width` / `fit_height` options to `Visualizer` that constrain output size and scale block dimensions accordingly.

**File:** `src/neuraldraft/api.py` — add to `Visualizer.__init__`.

**Tests:** `tests/test_api.py` — test constraint enforcement.

#### P3.2 — Zoom Levels
**Status:** `[ ]` not started

**What:** `macro` (current) vs `meso` (expanded N blocks with abbreviation) vs `micro` (single block interior).

**File:** `src/neuraldraft/api.py` — add `draw_meso()` method.

**Tests:** `tests/test_api.py` — add meso view tests.

#### P3.3 — Parameter-Proportional Block Widths
**Status:** `[ ]` not started

**What:** Currently only height scales with param_count. Add optional `scale_width=True` flag to `MacroLayout`.

**File:** `src/neuraldraft/layout/macro.py` — add `scale_width` parameter and logic.

**Tests:** `tests/layout/test_templates.py` — test width scaling.

---

### P4 — Interactive HTML Backend

#### P4.1 — HTML5 Canvas Backend
**Status:** `[ ]` not started

**What:** `HtmlCanvas(Canvas)` implementing the backend interface. Each shape gets `data-id` attributes for hover detection.

**File:** `src/neuraldraft/core/backends/html_backend.py`

**Tests:** `tests/core/test_html_backend.py`

#### P4.2 — Interactive Viewer
**Status:** `[ ]` not started

**What:** Minimal JS: pan/zoom on mouse drag/scroll, tooltip on hover showing layer name + param count, legend toggle.

**File:** `src/neuraldraft/interactive/` — JS files.

**Tests:** Manual QA.

---

### P5 — Code Quality Cleanup (More)

#### P5.5 — Example Consistency
**Status:** `[ ]` not started

**Problem:** Examples mix high-level `Visualizer` API and low-level `Renderer`/`SvgCanvas` calls.

**Fix:** Update examples to use `Visualizer` API consistently. Add comments showing how to switch between backends and styles.

**Files:** `examples/*.py`

---

## V. File Map

### Core
- `src/neuraldraft/core/projection.py` — Isometric and cabinet projection math
- `src/neuraldraft/core/primitives.py` — Shape, Cuboid, Trapezoid, GhostBlock, Stack, OperatorNode, FlowArrow, CompoundBlock, Cylinder, TextAnnotation, Bracket
- `src/neuraldraft/core/canvas.py` — Canvas ABC
- `src/neuraldraft/core/renderer.py` — Renderer: depth-sort, paint blocks, draw operators, draw annotations/brackets
- `src/neuraldraft/core/backends/svg_backend.py` — SVG output via drawsvg
- `src/neuraldraft/core/backends/cairo_backend.py` — PDF/PNG output via pycairo

### Ingestors
- `src/neuraldraft/ingestors/graph.py` — LogicalGraph, Node, Edge, NodeType
- `src/neuraldraft/ingestors/hf_config.py` — HF config ingestor
- `src/neuraldraft/ingestors/gguf.py` — GGUF/safetensors ingestor
- `src/neuraldraft/ingestors/pytorch_fx.py` — PyTorch FX ingestor
- `src/neuraldraft/ingestors/diffusers_config.py` — Diffusers config ingestor

### Layout
- `src/neuraldraft/layout/folding.py` — Semantic folding
- `src/neuraldraft/layout/macro.py` — Macro layout (end-to-end)
- `src/neuraldraft/layout/micro.py` — Micro layout (single block)
- `src/neuraldraft/layout/block_design.py` — Parameter-scaled block interior view
- `src/neuraldraft/layout/abbreviation.py` — Universal abbreviation utility
- `src/neuraldraft/layout/templates/transformer.py` — Transformer template
- `src/neuraldraft/layout/templates/dit.py` — DiT template
- `src/neuraldraft/layout/templates/vae.py` — VAE template
- `src/neuraldraft/layout/templates/unet.py` — UNet template
- `src/neuraldraft/layout/templates/mmdit.py` — MMDiT template
- `src/neuraldraft/layout/templates/moe.py` — MoE template
- `src/neuraldraft/layout/templates/deepseek_v3.py` — DeepSeek V3 template
- `src/neuraldraft/layout/templates/qwen_vl.py` — Qwen VL template

### API & Styles
- `src/neuraldraft/api.py` — Visualizer API, template dispatching
- `src/neuraldraft/styles/base.py` — StyleSheet, presets, `palette()` helper
- `src/neuraldraft/structure.py` — Architecture-aware structure dict builder
- `src/neuraldraft/skill.py` — Agent skill wrapper

### Tests
- `tests/test_api.py` — Visualizer API, save, chaining, styles, projection, micro view, skill wrapper, view sides
- `tests/test_structure.py` — Block type detection, transformer/MoE/encoder-decoder/conv structure builders, param counting
- `tests/core/test_projection.py` — Isometric and cabinet projection math
- `tests/core/test_primitives.py` — Scene, Cuboid, FlowArrow, Stack, GhostBlock, anchors, bounding boxes
- `tests/core/test_cairo_backend.py` — CairoCanvas rendering to PNG and PDF
- `tests/layout/test_templates.py` — All 8 templates: build() and build_from_params() correctness
- `tests/layout/test_folding.py` — detect_repetitions, fold_graph
- `tests/layout/test_block_design.py` — BlockDesignLayout rendering
- `tests/layout/test_abbreviation.py` — `build_abbreviated_column` utility
- `tests/ingestors/test_graph.py` — LogicalGraph topology, serialization
- `tests/ingestors/test_hf_config.py` — HF config ingestion
- `tests/ingestors/test_gguf.py` — GGUF parsing, key-to-graph
- `tests/ingestors/test_pytorch_fx.py` — PyTorch FX tracing
- `tests/integration/test_e2e_models.py` — End-to-end rendering (network tests, skipped by default)

---

## VI. Next Session Execution Plan

When a new agent session starts, it should follow this order:

1. **P5.4** — Finish palette helper: update all template files to use `from neuraldraft.styles.base import palette` and replace `palette[N] if len(palette) > N else "fallback"` with `palette(palette, N, "fallback")`. Also update `micro.py` and `block_design.py`.
2. **P5.3** — Templates re-exports: add `__init__.py` re-exports for `build` and `build_from_params` from each template.
3. **P5.1** — Type annotations: add return types and parameter annotations to internal helpers.
4. **Run full test suite** — `pytest tests/ -v` to verify everything passes.
5. **P1.1-P1.3** — Template quality improvements: dimension labels, z-depth layers, skip connections.
6. **P2.1-P2.4** — New templates: FLORENCE-2, Llama 4 Hybrid, Video Diffusion, Encoder-Decoder.
7. **P3.1-P3.3** — Dynamic parameter scaling: fit_width/fit_height, zoom levels, parameter-proportional widths.
8. **Run full test suite** — `pytest tests/ -v` to verify everything passes.

## VII. Changes Log

### 2026-04-24

#### P5.0 — Arrow/Block Draw Order Fix (renderer.py)
**Status:** `[x]` done
**Problem:** Arrowheads were drawn **on top of** their destination blocks instead of being occluded behind them.
**Fix:** In `renderer.py:161-175`, swapped the draw order in the interleaving loop: arrows to a block are now drawn **before** the block, so the block covers the arrowhead. Updated docstring.
**Tests:** 321 pass, 0 failures.

#### P5.0a — Duplicate palette() Function Fix (styles/base.py)
**Status:** `[x]` done
**Problem:** `palette()` function defined twice in `styles/base.py:145` and `:155`. Second definition overwrites first.
**Fix:** Removed duplicate. Kept version with `empty list` guard (`if not palette: return fallback`).
**Tests:** 321 pass, 0 failures.

#### VLM Verification
- Single-block test diagram parsed correctly by VLM
- HF models render correctly (gpt2, TinyLlama, Llama-3-8B, Mixtral-8x7B)
- SVG draw order confirmed: arrows → blocks → annotations ✅

> **Important:** After each phase, run the full test suite and document the changes in this workbook.
> **Environment:** Venv: `.venv/` (Python 3.14) — activate with `source .venv/bin/activate`.
> **Test command:** `pytest tests/ -v` (321 tests passing baseline).
> **Docs build:** `mkdocs build --config-file docs/mkdocs.yml --site-dir /tmp/neuraldraft_site`
