# NeuralDraft — Development TODO

> Track all implementation milestones across 4 phases.  
> Status: `[ ]` = not started · `[~]` = in progress · `[x]` = done

---

## Phase 0 — Project Scaffold

- [x] Define folder structure and `src`-layout convention
- [x] `pyproject.toml` — dependencies, optional extras (`hf`, `torch`, `gguf`, `dev`)
- [x] `TODO.md` — this file
- [x] `README.md` — project overview and quickstart
- [x] Package `__init__.py` stubs for all subpackages
- [x] `src/neuraldraft/__init__.py` — stub public API
- [x] `src/neuraldraft/core/__init__.py`
- [x] `src/neuraldraft/core/backends/__init__.py`
- [x] `src/neuraldraft/ingestors/__init__.py`
- [x] `src/neuraldraft/layout/__init__.py`
- [x] `src/neuraldraft/layout/templates/__init__.py`
- [x] `src/neuraldraft/styles/__init__.py`
- [x] `tests/__init__.py` stubs
- [x] `examples/` placeholder scripts
- [x] `docs/mkdocs.yml` skeleton

---

## Phase 1 — Isometric Rendering Core

### 1.1 Projection Engine (`src/neuraldraft/core/projection.py`)
- [x] `ProjectionMode` enum: `ISOMETRIC`, `CABINET`
- [x] `iso_project(x, y, z, alpha, k) -> tuple[float, float]` — cabinet/isometric formula
- [x] `ProjectionConfig` dataclass: `mode`, `alpha`, `k`, `scale`, `origin_u`, `origin_v`
- [x] `Projector` class: wraps config, exposes `project(x, y, z) -> (u, v)` and `project_many(points)`
- [x] Unit tests: verify known (x,y,z) → (u,v) values for both modes
- [x] Test: `project_many` preserves point order

### 1.2 Primitives (`src/neuraldraft/core/primitives.py`)
- [x] `StyleSpec` dataclass: `face_color`, `edge_color`, `edge_width`, `opacity`, `label_font_size`
- [x] `Cuboid` dataclass: `label`, `x`, `y`, `z`, `w`, `h`, `d`, `style: StyleSpec` — six faces
- [x] `FlowArrow` dataclass: `src_id`, `dst_id`, `routing` (`"over"` | `"under"`), `label`, `style`
- [x] `GhostBlock` dataclass: `label`, `x`, `y`, `z`, `w`, `h`, `d`, `style` (`"wireframe"` | `"translucent"`)
- [x] `Stack` dataclass: `block: Cuboid`, `repeat_n: int`, `label_format: str`, `offset_x/y/z`
- [x] `Scene` dataclass: ordered list of `Cuboid | GhostBlock | Stack | FlowArrow`

### 1.3 Canvas Abstraction (`src/neuraldraft/core/canvas.py`)
- [x] `Canvas` abstract base class
- [x] `draw_polygon(points, fill, stroke, stroke_width, opacity)` abstract method
- [x] `draw_line(p1, p2, stroke, stroke_width, dash)` abstract method
- [x] `draw_text(text, u, v, font_size, color, anchor)` abstract method
- [x] `save(path: str)` abstract method
- [x] `get_bounds() -> tuple[float, float, float, float]` for auto-sizing

### 1.4 SVG Backend (`src/neuraldraft/core/backends/svg_backend.py`)
- [x] `SvgCanvas(Canvas)` using `drawsvg`
- [x] Implement `draw_polygon`, `draw_line`, `draw_text`, `save`
- [x] Auto-compute `viewBox` from drawing bounds
- [x] Support `save("output.svg")` and `save("output.png")` (via drawsvg rasterize)
- [x] Test: render a single `Cuboid` to SVG — covered by API end-to-end test

### 1.5 Cairo Backend (`src/neuraldraft/core/backends/cairo_backend.py`)
- [x] `CairoCanvas(Canvas)` using `pycairo`
- [x] Implement `draw_polygon`, `draw_line`, `draw_text`, `save`
- [x] Support `save("output.pdf")` and `save("output.png")`
- [x] Test: render to PNG and PDF, verify file is created, non-empty, and PDF header is valid

### 1.6 Renderer Wiring
- [x] `src/neuraldraft/core/renderer.py` — `Renderer` class: takes `Scene + Projector + Canvas`, iterates primitives, calls `canvas.draw_*`
- [x] Render order: back-faces first (painter's algorithm sort by z-depth of centroid)
- [x] `Stack` expansion: render `n` copies with `offset_x/y/z` increments
- [x] `GhostBlock` renders with dashed edges and low opacity fill
- [x] Test: render a `Scene` end-to-end → SVG (covered by `test_api.py::test_save_svg`)

---

## Phase 2 — Architecture Intelligence Layer

### 2.1 Logical Graph (`src/neuraldraft/ingestors/graph.py`)
- [x] `NodeType` enum: `LINEAR`, `ATTENTION`, `NORM`, `ACTIVATION`, `CONV`, `POOL`, `EMBEDDING`, `ROUTER`, `EXPERT`, `UNKNOWN`
- [x] `Node` dataclass: `id`, `type: NodeType`, `label`, `meta: dict` (hidden_size, heads, etc.)
- [x] `Edge` dataclass: `src`, `dst`, `label`, `is_skip: bool`
- [x] `LogicalGraph` class: `nodes`, `edges`, `add_node`, `add_edge`, `successors`, `predecessors`
- [x] `AbbreviatedStack` dataclass: `representative_node`, `count`, `label`
- [x] `LogicalGraph.to_dict() / from_dict()` for serialization
- [x] Test: build a graph manually, assert topology is correct

### 2.2 HuggingFace Ingestor (`src/neuraldraft/ingestors/hf_config.py`)
- [x] `from_huggingface(repo_id: str, token: str | None) -> LogicalGraph`
- [x] Read `num_hidden_layers`, `hidden_size`, `num_attention_heads`, `model_type`, `intermediate_size`
- [x] Map `model_type` to a known architecture template name (e.g., `"llama"` → `transformer`)
- [x] Emit one node per layer type group (embedding, N × transformer block, LM head)
- [x] Test: mock `AutoConfig` with a small config dict, assert correct node count and types

### 2.3 GGUF/Safetensors Ingestor (`src/neuraldraft/ingestors/gguf.py`)
- [x] `from_gguf(path: str) -> LogicalGraph` — parse GGUF metadata using `gguf` library
- [x] `from_safetensors(path: str) -> LogicalGraph` — parse key names from safetensors metadata
- [x] Key pattern regex: `blk\.(\d+)\.(attn_k|attn_q|attn_v|ffn_gate|ffn_up)` → layer index + type
- [x] Infer layer count from max block index, hidden_size from weight tensor shapes
- [x] Test: create a minimal fake metadata dict, assert layer count extracted correctly

### 2.4 PyTorch FX Ingestor (`src/neuraldraft/ingestors/pytorch_fx.py`)
- [x] `from_pytorch(model) -> LogicalGraph` where model is `nn.Module`
- [x] Use `torch.fx.symbolic_trace` if available, fall back to `named_modules()` walk
- [x] Map FX op types to `NodeType`
- [x] Test: trace a tiny `nn.Sequential` model, assert nodes and edges

### 2.5 Semantic Folding (`src/neuraldraft/layout/folding.py`)
- [x] `detect_repetitions(graph: LogicalGraph) -> list[tuple[int, int, int]]` — returns `(start, end, count)` tuples
- [x] `fold_graph(graph: LogicalGraph) -> LogicalGraph` — replace repetitive spans with `AbbreviatedStack` nodes
- [x] Configurable min repetitions threshold (default 2)
- [x] Test: a 32-block transformer graph folds to ≤ 5 visible nodes

---

## Phase 3 — Style & Layout Engine

### 3.1 Style System (`src/neuraldraft/styles/`)
- [x] `StyleSheet` dataclass (`base.py`): `background`, `face_palette: list[str]`, `edge_color`, `text_color`, `font_family`, `font_size`, `arrow_style`, `line_width`
- [x] `paper_isometric` preset: white bg, muted blue/gray palette, thin black edges
- [x] `dark_isometric` preset: dark bg, vivid blue/purple palette
- [x] `blueprint` preset: dark blue bg, cyan wireframe edges
- [x] `minimal_flat` preset: white bg, flat pastel palette
- [x] `get_style(name: str) -> StyleSheet` registry function

### 3.2 Macro Layout (`src/neuraldraft/layout/macro.py`)
- [x] `MacroLayout` class: takes `LogicalGraph + StyleSheet`
- [x] Assign 3D `(x, y, z)` positions: nodes laid out left-to-right along x-axis
- [x] Block sizing: proportional to `hidden_size` in `node.meta` (height), constant depth
- [x] `AbbreviatedStack` → `Stack` primitive with visual break cuts
- [x] `is_skip=True` edges → `FlowArrow(routing="under")`
- [x] Returns `Scene`
- [x] Test: a 4-node linear graph produces a Scene with 4 Cuboids, left-to-right

### 3.3 Micro Layout (`src/neuraldraft/layout/micro.py`)
- [x] `MicroLayout` class: takes a single `Node + StyleSheet`
- [x] Transformer block: Pre-LN vs Post-LN mode flag
- [x] Renders: LayerNorm → Q/K/V projection split → Attention → residual add → LayerNorm → MLP → residual add
- [x] Returns `Scene`
- [x] Test: a transformer node produces ≥ 7 cuboids in Scene

### 3.4 Architecture Templates (`src/neuraldraft/layout/templates/`)

#### transformer.py
- [x] `build(graph, style)` → `Scene`
- [x] Stacked blocks along y-axis, embedding block at bottom, LM-head at top
- [x] Fold repeated blocks into `Stack`
- [x] Residual arrows as `FlowArrow(routing="over")`

#### mmdit.py
- [x] `build(graph, style)` / `build_from_params(...)` → `Scene`
- [x] Two vertical columns (text stream left, image/latent stream right)
- [x] Horizontal `FlowArrow` bridges at joint attention layers
- [x] Separate color palette for each modality track

#### vae.py
- [x] `build(graph, style)` / `build_from_dims(...)` → `Scene`
- [x] Encoder blocks: decreasing `w` (width) left → center
- [x] Bottleneck: narrowest block at center, labeled with latent dim
- [x] Decoder blocks: increasing `w` center → right (mirror of encoder)

#### unet.py
- [x] `build(graph, style)` / `build_from_levels(...)` → `Scene`
- [x] Encoder arm and decoder arm arranged as a U
- [x] Dashed `FlowArrow` skip connections with `is_skip=True`

#### moe.py
- [x] `build(graph, style)` / `build_from_params(...)` → `Scene`
- [x] Router node at top center
- [x] Fan-out `FlowArrow`s to N expert columns below
- [x] `top_k` experts as solid Cuboids; remaining as `GhostBlock` / dashed arrows

---

## Phase 4 — Public API & Agent Skill

### 4.1 Visualizer API (`src/neuraldraft/api.py`)
- [x] `Visualizer(style: str | StyleSheet, backend: str, projection: str)` class
- [x] `backend` choices: `"svg"` (default), `"cairo"`
- [x] `projection` choices: `"isometric"` (default), `"cabinet"`
- [x] `draw_macro(graph, abbreviate_layers: bool) -> Scene`
- [x] `draw_micro(graph, node_id: str) -> Scene`
- [x] `save(path: str)` — dispatches to correct backend, infers format from extension
- [x] Test: end-to-end `Visualizer` with a 2-node mock graph → `save("test.svg")` produces a valid SVG file

### 4.2 Top-level Ingestor Functions (`src/neuraldraft/__init__.py`)
- [x] `from_huggingface(repo_id, token=None) -> LogicalGraph` re-export
- [x] `from_gguf(path) -> LogicalGraph` re-export
- [x] `from_safetensors(path) -> LogicalGraph` re-export
- [x] `from_pytorch(model) -> LogicalGraph` re-export
- [x] `Visualizer`, `Cuboid`, `FlowArrow`, `GhostBlock`, `Stack` re-exports
- [x] `__version__ = "0.1.0"`

### 4.3 Agent Skill Wrapper (`src/neuraldraft/skill.py`)
- [x] JSON schema for tool input: `model_source`, `source_type`, `style`, `layout`, `output_path`, `abbreviate_layers`
- [x] `NEURALDRAFT_TOOL_SCHEMA: dict` constant
- [x] `run_skill(params: dict) -> dict` — executes full pipeline, returns `{"status", "output_path", "summary"}`
- [x] Validate `source_type` against allowed values at boundary
- [x] Test: call `run_skill` with a mock params dict, assert dict keys in response

### 4.4 Examples (`examples/`)
- [x] `llama2_macro.py` — HF ingestor + macro layout → SVG
- [x] `vae_funnel.py` — manual VAE graph + VAE template → SVG
- [x] `unet_skip.py` — UNet template with skip arrows → SVG
- [x] `moe_routing.py` — MoE template with router fan-out → SVG

### 4.5 Documentation (`docs/`)
- [x] `mkdocs.yml` — site config, Material theme, nav structure
- [x] `docs/index.md` — overview, install instructions, quickstart code snippet
- [x] `docs/api/` — auto-generated API reference via mkdocstrings (6 pages)
- [x] `docs/gallery/` — one page per example with rendered SVG image embed (5 pages)
- [x] `docs/guide/` — GGUF-to-SVG walkthrough, PyTorch-to-PDF walkthrough, HF-to-SVG, install, quickstart (5 pages)

## Known Decisions & Non-Goals
- `torch` + `transformers` intentionally optional extras (heavy deps)
- No GPU/training code anywhere in the package
- No Matplotlib, TikZ, or Graphviz — SVG/Cairo only
- No manual `(x,y,z)` coordinate specification required from user — layout engine handles it
- CI/CD and PyPI publishing: out of scope for v0.1

---

## v2 Reframe — Shape System & Extended Templates

### P1 — Shape ABC + Anchors + Auto-sizing
- [x] `Shape` abstract base class with `anchors()`, `bounding_box()`, `centroid()`
- [x] `Cuboid`, `GhostBlock`, `OperatorNode` inherit from `Shape`
- [x] `_box_anchors()` helper for standard named anchor points
- [x] `src_anchor` / `dst_anchor` fields on `FlowArrow` for anchor-based routing
- [x] Renderer uses `Shape.anchors()` for arrow endpoint resolution
- [x] `compute_scene_bounds()` + `Canvas.set_viewbox()` for auto-sizing

### P2 — New Shape Primitives
- [x] `Trapezoid(Shape)` — tapered 3D block with `h_in` / `h_out`
- [x] `Cylinder(Shape)` — isometric 3D cylinder for data stores / KV caches
- [x] `Bracket` — screen-space grouping annotation with tick marks
- [x] Renderer: `_draw_cylinder()`, `_draw_bracket()`, `_silhouette_proj()`
- [x] Canvas: `draw_text_projected()`, `draw_operator_symbol()`

### P3 — CompoundBlock Container
- [x] `CompoundBlock(Shape)` — groups child primitives into a single logical unit
- [x] Auto-computed bounding box / anchors from children
- [x] Renderer flattens children via recursive `_collect()`
- [x] External `FlowArrow`s can target a `CompoundBlock` as a whole
- [x] `Scene.get_by_id()` searches inside `CompoundBlock` and `Stack`

### P4 — Universal Abbreviation
- [x] `src/neuraldraft/layout/abbreviation.py` — `build_abbreviated_column()` utility
- [x] `AbbreviatedColumnResult` dataclass: primitives, shown_ids, column_center_x, y_extent
- [x] Configurable: label functions, n_shown, n_closing, caption, dot separator style
- [x] Refactored `moe.py` abbreviated mode to use the new utility (zero behavior change)
- [x] 12 dedicated tests in `tests/layout/test_abbreviation.py`

### P5 — Architecture Templates: DeepSeek V3, Qwen VL
- [x] `src/neuraldraft/layout/templates/deepseek_v3.py` — MLA + shared/routed MoE experts
  - [x] Embed → MLA (compressed KV) → Router → abbreviated expert column + shared expert → ⊕ → Head
  - [x] `Bracket` annotation for `× N layers`
  - [x] `build_from_params()` and `build()` from LogicalGraph
- [x] `src/neuraldraft/layout/templates/qwen_vl.py` — dual-track vision-language model
  - [x] Image → ViT Encoder (Stack × L_v) → Visual Adapter + Text → Token Embed → ∥ Concat → LLM Decoder (Stack × L_t) → Head
  - [x] `build_from_params()` and `build()` from LogicalGraph
- [x] Registered `deepseek_v3` and `qwen_vl` in `api.py` template registry
- [x] 7 new template tests (shared expert, abbreviated experts, graph build, stacks)

### P6 — Polish
- [x] Full test suite green: **191 tests passing**
- [x] All existing examples render correctly after refactors

---

## Environment
- Venv: `.venv/` (Python 3.14) — activate with `source .venv/bin/activate`
- Run tests: `.venv/bin/pytest tests/ -v`
- Test count: **191 passing** (0 failing)
- Build docs: `.venv/bin/mkdocs build --config-file docs/mkdocs.yml --site-dir /tmp/neuraldraft_site`

---

_Last updated: v2 reframe complete (P1–P6). 191/191 tests passing._
