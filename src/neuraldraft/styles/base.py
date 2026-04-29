"""Style system for NeuralDraft.

A :class:`StyleSheet` controls every visual aspect of a diagram.
Pre-defined presets are registered in this module and retrievable via
:func:`get_style`.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class StyleSheet:
    """Visual configuration for a NeuralDraft diagram.

    Attributes:
        name: Human-readable identifier for this style.
        background: Canvas background color (CSS string).
        face_palette: Ordered list of face fill colors — one per semantic node type.
        edge_color: Default edge/outline stroke color.
        text_color: Default label text color.
        font_family: Font family for all labels.
        font_size: Base font size in points.
        arrow_style: Arrow line style (``"solid"`` or ``"dashed"``).
        line_width: Default stroke width for edges in screen pixels.
    """

    name: str = "paper_isometric"
    background: str = "#ffffff"
    face_palette: list[str] = field(default_factory=lambda: [
        "#a8c8e8",  # 0  Embedding          — muted blue
        "#f4a261",  # 1  Attention           — warm orange
        "#a2d2a4",  # 2  Linear/MLP          — muted green
        "#d4a5d4",  # 3  Norm                — soft purple
        "#f6c9a0",  # 4  Activation          — peach
        "#b5cfe8",  # 5  Conv                — steel blue
        "#e8c4a8",  # 6  Output/Head         — tan
        "#c8e6c9",  # 7  Extra               — light green
        "#ffd6a5",  # 8  PATCH_EMBED         — warm amber
        "#caffbf",  # 9  TIMESTEP_EMBED      — mint
        "#fdffb6",  # 10 MODULATION (adaLN)  — pale yellow
        "#bde0fe",  # 11 CONDITIONING        — sky blue
        "#ffafcc",  # 12 CROSS_ATTN          — rose
    ])
    edge_color: str = "#2c3e50"
    text_color: str = "#1a1a2e"
    font_family: str = "sans-serif"
    font_size: float = 13.0
    arrow_style: str = "solid"
    line_width: float = 1.5


# ---------------------------------------------------------------------------
# Built-in presets
# ---------------------------------------------------------------------------

_PRESETS: dict[str, StyleSheet] = {}


def _register(style: StyleSheet) -> StyleSheet:
    _PRESETS[style.name] = style
    return style


PAPER_ISOMETRIC = _register(StyleSheet(
    name="paper_isometric",
    background="#ffffff",
    face_palette=[
        "#a8c8e8", "#f4a261", "#a2d2a4", "#d4a5d4",
        "#f6c9a0", "#b5cfe8", "#e8c4a8", "#c8e6c9",
        "#ffd6a5", "#caffbf", "#fdffb6", "#bde0fe", "#ffafcc",
    ],
    edge_color="#2c3e50",
    text_color="#1a1a2e",
    font_family="sans-serif",
    font_size=13.0,
    line_width=1.5,
))

DARK_ISOMETRIC = _register(StyleSheet(
    name="dark_isometric",
    background="#1a1a2e",
    face_palette=[
        "#4a90d9", "#e05c1a", "#2ecc71", "#9b59b6",
        "#e67e22", "#2980b9", "#d35400", "#27ae60",
        "#e6a840", "#58d08e", "#d4c84a", "#5ba8d4", "#d4608a",
    ],
    edge_color="#ecf0f1",
    text_color="#ecf0f1",
    font_family="sans-serif",
    font_size=13.0,
    line_width=1.2,
))

BLUEPRINT = _register(StyleSheet(
    name="blueprint",
    background="#0d2137",
    face_palette=[
        "#1a4f7a", "#0e6e9a", "#0d5c6e", "#1a3a5c",
        "#0a4a6a", "#0c5577", "#164a6a", "#0e3f5f",
    ],
    edge_color="#4fc3f7",
    text_color="#b3e5fc",
    font_family="monospace",
    font_size=12.0,
    arrow_style="dashed",
    line_width=1.0,
))

MINIMAL_FLAT = _register(StyleSheet(
    name="minimal_flat",
    background="#fafafa",
    face_palette=[
        "#e3f2fd", "#fff3e0", "#e8f5e9", "#f3e5f5",
        "#fce4ec", "#e0f7fa", "#fff8e1", "#f9fbe7",
    ],
    edge_color="#546e7a",
    text_color="#37474f",
    font_family="sans-serif",
    font_size=12.0,
    line_width=1.0,
))


def get_style(name: str) -> StyleSheet:
    """Retrieve a built-in style preset by name.

    Args:
        name: One of ``"paper_isometric"``, ``"dark_isometric"``,
              ``"blueprint"``, ``"minimal_flat"``.

    Returns:
        A :class:`StyleSheet` instance.

    Raises:
        ValueError: If *name* is not a registered preset.
    """
    if name not in _PRESETS:
        available = ", ".join(sorted(_PRESETS))
        raise ValueError(f"Unknown style '{name}'. Available: {available}")
    return _PRESETS[name]


def palette(palette: list[str], idx: int, fallback: str) -> str:
    """Safely index into *palette* with bounds-check and fallback.

    Replaces the inline pattern ``palette[N] if len(palette) > N else fallback``
    used throughout the template modules.
    """
    if not palette:
        return fallback
    return palette[idx] if len(palette) > idx else fallback
