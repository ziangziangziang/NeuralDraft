"""Public Visualizer API — the primary user-facing class in NeuralDraft.

Example::

    import neuraldraft as nd

    model = nd.from_huggingface("meta-llama/Llama-2-7b-hf")
    viz = nd.Visualizer(style="paper_isometric")
    viz.draw_macro(model, abbreviate_layers=True)
    viz.save("llama2.svg")
"""

from __future__ import annotations

import os
from typing import Union

from neuraldraft.architecture import spec_to_graph
from neuraldraft.core.canvas import Canvas
from neuraldraft.core.primitives import Scene
from neuraldraft.core.projection import ProjectionConfig, Projector
from neuraldraft.core.renderer import Renderer
from neuraldraft.ingestors.graph import LogicalGraph, Node
from neuraldraft.layout.block_design import BlockDesignLayout
from neuraldraft.layout.macro import MacroLayout
from neuraldraft.layout.micro import MicroLayout
from neuraldraft.structure import build_architecture, build_structure
from neuraldraft.styles.base import StyleSheet, get_style


class _NullCanvas(Canvas):
    """Throw-away canvas used for bounds-only pre-pass (all draw calls are no-ops)."""

    def draw_polygon(self, *_, **__) -> None: pass
    def draw_line(self, *_, **__) -> None: pass
    def draw_text(self, *_, **__) -> None: pass
    def draw_circle(self, *_, **__) -> None: pass
    def save(self, *_, **__) -> None: pass


# ---------------------------------------------------------------------------
# Template dispatching
# ---------------------------------------------------------------------------

_TEMPLATE_REGISTRY: dict[str, str] = {
    "transformer": "neuraldraft.layout.templates.transformer",
    "mmdit": "neuraldraft.layout.templates.mmdit",
    "vae": "neuraldraft.layout.templates.vae",
    "unet": "neuraldraft.layout.templates.unet",
    "moe": "neuraldraft.layout.templates.moe",
    "deepseek_v3": "neuraldraft.layout.templates.deepseek_v3",
    "hybrid_moe": "neuraldraft.layout.templates.hybrid_moe",
    "encoder_decoder": "neuraldraft.layout.templates.encoder_decoder",
    "qwen_vl": "neuraldraft.layout.templates.qwen_vl",
    "dit": "neuraldraft.layout.templates.dit",
    "video_diffusion": "neuraldraft.layout.templates.video_diffusion",
    "ssm_hybrid": "neuraldraft.layout.templates.ssm_hybrid",
}


def _resolve_template(graph: LogicalGraph) -> str | None:
    """Detect which architecture template to use from graph metadata."""
    for node in graph.nodes:
        tmpl = node.meta.get("architecture_template")
        if tmpl:
            return tmpl
    return None


def _run_template(template_name: str, graph: LogicalGraph, style: StyleSheet) -> Scene:
    """Dynamically import and run a template's ``build()`` function."""
    import importlib
    module_path = _TEMPLATE_REGISTRY.get(template_name)
    if module_path is None:
        # Fall back to macro layout
        return MacroLayout(style).layout(graph)
    mod = importlib.import_module(module_path)
    return mod.build(graph, style)


# ---------------------------------------------------------------------------
# Canvas factory
# ---------------------------------------------------------------------------

def _make_canvas(backend: str, path: str, width: float, height: float):
    ext = os.path.splitext(path)[1].lower()
    # PNG and PDF always use the Cairo backend (pycairo, always installed).
    # SVG uses the drawsvg backend.
    # The `backend` kwarg can force Cairo for SVG output too.
    use_cairo = ext in (".pdf", ".png") or backend == "cairo"
    if use_cairo:
        from neuraldraft.core.backends.cairo_backend import CairoCanvas
        fmt = "pdf" if ext == ".pdf" else "png"
        canvas = CairoCanvas(width=width, height=height, output_format=fmt)
        canvas.setup(path)
        return canvas
    else:
        from neuraldraft.core.backends.svg_backend import SvgCanvas
        return SvgCanvas(width=width, height=height)


# ---------------------------------------------------------------------------
# Visualizer
# ---------------------------------------------------------------------------

class Visualizer:
    """Orchestrates ingestors, layout, projection, and rendering.

    Args:
        style: Style preset name (``"paper_isometric"``, ``"dark_isometric"``,
               ``"blueprint"``, ``"minimal_flat"``) or a :class:`~neuraldraft.styles.base.StyleSheet`.
        backend: Output backend: ``"svg"`` (default) or ``"cairo"``.
        projection: Projection mode: ``"isometric"`` (default) or ``"cabinet"``.
        canvas_width: Canvas width in pixels.  Defaults to 900.
        canvas_height: Canvas height in pixels.  Defaults to 600.
    """

    def __init__(
        self,
        style: Union[str, StyleSheet] = "paper_isometric",
        backend: str = "svg",
        projection: str = "isometric",
        view_side: str = "left",
        canvas_width: float = 900.0,
        canvas_height: float = 600.0,
    ) -> None:
        if isinstance(style, str):
            self._style = get_style(style)
        else:
            self._style = style

        self._backend = backend.lower()
        self._projection = projection.lower()
        self._view_side = view_side.lower()
        self._canvas_width = canvas_width
        self._canvas_height = canvas_height
        self._scene: Scene | None = None

    def draw_macro(
        self,
        graph: LogicalGraph | dict,
        abbreviate_layers: bool = True,
        template: str | None = None,
    ) -> "Visualizer":
        """Generate a macro end-to-end architecture scene.

        Detects the architecture template from *graph* metadata unless
        *template* is explicitly specified.

        Args:
            graph: A :class:`~neuraldraft.ingestors.graph.LogicalGraph` from any ingestor.
            abbreviate_layers: Collapse repeated blocks into stacks (default True).
            template: Force a specific template (``"transformer"``, ``"vae"``, etc.).
                      If None, auto-detected from graph metadata.

        Returns:
            ``self`` for chaining.
        """
        if isinstance(graph, dict):
            if template is None or template == "auto":
                template = graph.get("template")
            graph = spec_to_graph(graph)

        if template == "auto":
            template = None

        if template is None:
            template = _resolve_template(graph)

        if template and template in _TEMPLATE_REGISTRY:
            self._scene = _run_template(template, graph, self._style)
        else:
            self._scene = MacroLayout(self._style, abbreviate_layers=abbreviate_layers).layout(graph)
        return self

    def draw_micro(
        self,
        graph: LogicalGraph,
        node_id: str | None = None,
        pre_ln: bool = True,
    ) -> "Visualizer":
        """Generate an exploded micro view of a single module.

        Args:
            graph: The logical graph.
            node_id: Which node to explode.  If None, picks the first Attention node.
            pre_ln: Pre-LayerNorm layout for Transformer blocks.

        Returns:
            ``self`` for chaining.
        """
        target_node: Node | None = None
        if node_id is not None:
            target_node = graph.get_node(node_id)
        else:
            from neuraldraft.ingestors.graph import NodeType
            for node in graph.nodes:
                if node.type == NodeType.ATTENTION:
                    target_node = node
                    break
            if target_node is None:
                target_node = graph.nodes[0] if graph.nodes else None

        if target_node is None:
            raise ValueError("No suitable node found for micro view.")

        self._scene = MicroLayout(self._style, pre_ln=pre_ln).layout(target_node)
        return self

    def draw_block_design(
        self,
        structure: dict,
        *,
        show_shapes: bool = False,
    ) -> "Visualizer":
        """Generate a parameter-scaled interior view of one transformer block.

        Reads a *structure dict* (as returned by ``build_structure()`` or
        assembled manually) and renders all sub-modules of the first
        transformer block it finds, with block heights proportional to
        ``log₂(parameter_count)``.

        Args:
            structure: Model structure dict with ``"architecture"`` and
                       ``"execution_graph"`` keys.
            show_shapes: If True, annotate each block with its weight tensor
                         shape (e.g. ``[4096, 2048]``).

        Returns:
            ``self`` for chaining.
        """
        self._scene = BlockDesignLayout(
            self._style, show_shapes=show_shapes,
        ).layout(structure)
        return self

    @staticmethod
    def build_structure(config, repo_id: str = "") -> dict:
        """Build a canonical structure dict from a HF config or plain dict.

        Delegates to :func:`neuraldraft.structure.build_structure`.

        Args:
            config: A ``transformers.AutoConfig`` instance (or plain dict).
            repo_id: Optional model identifier.

        Returns:
            A structure dict consumable by :meth:`draw_block_design`.
        """
        return build_structure(config, repo_id=repo_id)

    @staticmethod
    def build_architecture(config, repo_id: str = "") -> dict:
        """Build a canonical architecture spec from a HF config or plain dict."""
        return build_architecture(config, repo_id=repo_id)

    def draw_scene(self, scene: Scene) -> "Visualizer":
        """Set a pre-built :class:`~neuraldraft.core.primitives.Scene` directly.

        Use this when working with template functions that return a ``Scene``
        object directly (e.g. ``build_from_dims``, ``build_from_levels``).

        Args:
            scene: The scene to render on the next :meth:`save` call.

        Returns:
            ``self`` for chaining.
        """
        self._scene = scene
        return self

    def save(self, path: str) -> str:
        """Render the current scene and write it to *path*.

        The output format is determined by the file extension:
        ``.svg``, ``.pdf``, or ``.png``.

        Args:
            path: Destination file path.

        Returns:
            The absolute path of the saved file.

        Raises:
            RuntimeError: If neither :meth:`draw_macro` nor :meth:`draw_micro` was called first.
        """
        if self._scene is None:
            raise RuntimeError("Call draw_macro() or draw_micro() before save().")

        _SCALE = 60.0
        _PAD = 40.0

        def _build_cfg(origin_u: float, origin_v: float) -> ProjectionConfig:
            if self._projection == "cabinet":
                return ProjectionConfig.cabinet(scale=_SCALE, origin_u=origin_u, origin_v=origin_v)
            elif self._view_side == "right":
                return ProjectionConfig.isometric_right(scale=_SCALE, origin_u=origin_u, origin_v=origin_v)
            else:
                return ProjectionConfig.isometric(scale=_SCALE, origin_u=origin_u, origin_v=origin_v)

        # Pass 1 — measure content extent with origin at (0, 0) so raw pixel
        # coordinates directly give us the required canvas size.
        r0 = Renderer(_NullCanvas(), Projector(_build_cfg(0.0, 0.0)))
        min_u, min_v, max_u, max_v = r0.compute_scene_bounds(self._scene, padding=_PAD)

        canvas_w = max(max_u - min_u, 100.0)
        canvas_h = max(max_v - min_v, 100.0)

        # Pass 2 — render onto a correctly-sized canvas, with the projection
        # origin shifted so (min_u, min_v) maps exactly to screen (0, 0).
        canvas = _make_canvas(self._backend, path, canvas_w, canvas_h)
        projector = Projector(_build_cfg(-min_u, -min_v))
        renderer = Renderer(canvas, projector)
        renderer.render(self._scene)

        # For SVG also update the explicit viewBox/size attributes.
        canvas.set_viewbox(0.0, 0.0, canvas_w, canvas_h)

        canvas.save(path)
        return os.path.abspath(path)

    @property
    def scene(self) -> Scene | None:
        """The most recently generated :class:`~neuraldraft.core.primitives.Scene`."""
        return self._scene
