"""Universal column abbreviation utility for large repeated-block layouts.

Templates that need to visualise *N* ≫ visible items in a column can call
:func:`build_abbreviated_column` to produce a compact visual group::

    [Active 1]  ┐
    [Active 2]  ┘  n_shown visible blocks
    ·  ·  ·       dots separator
    [Ghost N-1] ┐
    [Ghost N  ] ┘  n_closing wireframe closers
    caption text

The utility returns an :class:`AbbreviatedColumnResult` containing
all generated primitives and the IDs of the visible "active" blocks
(so the calling template can wire arrows to them).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from neuraldraft.core.primitives import (
    Cuboid,
    GhostBlock,
    StyleSpec,
    TextAnnotation,
)


@dataclass
class AbbreviatedColumnResult:
    """Outcome of :func:`build_abbreviated_column`.

    Attributes:
        primitives: All visual primitives (active blocks, dots, ghosts, caption).
        shown_ids: Ordered IDs of the visible *active* blocks at the top.
        column_center_x: X-centre of the column in 3-D space.
        y_extent: ``(bottom_y, top_y)`` of the entire column.
    """

    primitives: list = field(default_factory=list)
    shown_ids: list[str] = field(default_factory=list)
    column_center_x: float = 0.0
    y_extent: tuple[float, float] = (0.0, 0.0)


def build_abbreviated_column(
    total: int,
    n_shown: int,
    *,
    x: float,
    y_center: float = 0.0,
    slot_spacing: float = 1.5,
    block_w: float = 1.8,
    block_h: float = 1.0,
    block_d: float = 1.0,
    n_closing: int = 2,
    label_fn: Callable[[int], str] | None = None,
    closing_label_fn: Callable[[int, int], str] | None = None,
    active_style: StyleSpec | None = None,
    ghost_style: StyleSpec | None = None,
    id_prefix: str = "item",
    caption: str = "",
    caption_color: str = "#555555",
    caption_font_size: float = 9.5,
    dots_color: str = "#bbbbbb",
    dots_font_size: float = 14.0,
) -> AbbreviatedColumnResult:
    """Build an abbreviated column of repeated blocks.

    Parameters
    ----------
    total:
        Total number of items represented by this column.
    n_shown:
        How many "active" blocks to render at the top of the column.
    x:
        Left-edge x-position of every block in the column.
    y_center:
        Vertical centre of the entire column layout.
    slot_spacing:
        Vertical distance between adjacent slot centres.
    block_w, block_h, block_d:
        Dimensions of each block.
    n_closing:
        Number of wireframe ghost blocks shown at the bottom.
    label_fn:
        ``(index) → label`` for active blocks.  Defaults to ``"#1", "#2", …``
    closing_label_fn:
        ``(j, total) → label`` for the *j*-th closing ghost.  Defaults to
        labelling from the end, e.g. ``"#127", "#128"`` for *total* = 128.
    active_style:
        :class:`StyleSpec` for active (solid) blocks.
    ghost_style:
        :class:`StyleSpec` for closing ghost blocks.
    id_prefix:
        ID prefix — active blocks get ``"{prefix}_{i}"``, ghosts get
        ``"{prefix}_last_{j}"``.
    caption:
        Text placed below the column (e.g. ``"128 experts · top-2"``).
    caption_color, caption_font_size:
        Style for the caption :class:`TextAnnotation`.
    dots_color, dots_font_size:
        Style for the ``"· · ·"`` separator.

    Returns
    -------
    AbbreviatedColumnResult
    """
    _n_closing = n_closing  # capture for closures

    if label_fn is None:
        label_fn = lambda i: f"#{i + 1}"
    if closing_label_fn is None:
        closing_label_fn = lambda j, tot: f"#{tot - _n_closing + j + 1}"
    if active_style is None:
        active_style = StyleSpec()
    if ghost_style is None:
        ghost_style = StyleSpec(opacity=0.38, dash_array="4 2")

    n_slots = n_shown + 1 + n_closing  # active + dots + closing ghosts
    total_span = (n_slots - 1) * slot_spacing
    start_y = y_center - total_span / 2
    col_cx = x + block_w / 2

    primitives: list = []
    shown_ids: list[str] = []

    # ── Active blocks — top slots (highest y → top of screen) ────────
    for i in range(n_shown):
        slot = (n_slots - 1) - i  # first active at top-most slot
        yc = start_y + slot * slot_spacing
        eid = f"{id_prefix}_{i}"
        primitives.append(Cuboid(
            label=label_fn(i),
            x=x, y=yc - block_h / 2, z=0.0,
            w=block_w, h=block_h, d=block_d,
            style=active_style,
            id=eid,
        ))
        shown_ids.append(eid)

    # ── Dots separator ────────────────────────────────────────────────
    dots_slot = n_closing
    dots_yc = start_y + dots_slot * slot_spacing
    primitives.append(TextAnnotation(
        text="·  ·  ·",
        x=col_cx, y=dots_yc, z=block_d / 2,
        font_size=dots_font_size,
        color=dots_color,
        anchor="middle",
    ))

    # ── Closing ghost blocks — bottom slots ──────────────────────────
    for j in range(n_closing):
        slot = n_closing - 1 - j
        yc = start_y + slot * slot_spacing
        eid = f"{id_prefix}_last_{j}"
        primitives.append(GhostBlock(
            label=closing_label_fn(j, total),
            x=x, y=yc - block_h / 2, z=0.0,
            w=block_w, h=block_h, d=block_d,
            ghost_style="wireframe",
            style=ghost_style,
            id=eid,
        ))

    # ── Caption below column ─────────────────────────────────────────
    if caption:
        col_bottom_y = start_y - block_h / 2 - 0.55
        primitives.append(TextAnnotation(
            text=caption,
            x=col_cx, y=col_bottom_y, z=block_d / 2,
            font_size=caption_font_size,
            color=caption_color,
            anchor="middle",
        ))

    # ── Compute y extent ─────────────────────────────────────────────
    top_y = start_y + (n_slots - 1) * slot_spacing + block_h / 2
    bot_y = start_y - block_h / 2

    return AbbreviatedColumnResult(
        primitives=primitives,
        shown_ids=shown_ids,
        column_center_x=col_cx,
        y_extent=(bot_y, top_y),
    )
