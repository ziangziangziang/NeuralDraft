"""Tests for the universal abbreviation utility."""

import pytest
from neuraldraft.core.primitives import Cuboid, GhostBlock, TextAnnotation
from neuraldraft.layout.abbreviation import build_abbreviated_column


class TestBuildAbbreviatedColumn:
    def test_returns_correct_shown_ids(self):
        result = build_abbreviated_column(
            total=128, n_shown=3, x=0.0, id_prefix="expert",
        )
        assert result.shown_ids == ["expert_0", "expert_1", "expert_2"]

    def test_active_blocks_above_ghosts(self):
        result = build_abbreviated_column(
            total=64, n_shown=2, x=0.0, n_closing=2, id_prefix="e",
        )
        actives = [p for p in result.primitives if isinstance(p, Cuboid)]
        ghosts = [p for p in result.primitives if isinstance(p, GhostBlock)]
        assert len(actives) == 2
        assert len(ghosts) == 2
        min_active_y = min(a.y for a in actives)
        max_ghost_y = max(g.y for g in ghosts)
        assert min_active_y > max_ghost_y

    def test_dots_annotation_present(self):
        result = build_abbreviated_column(total=100, n_shown=2, x=0.0)
        dots = [
            p for p in result.primitives
            if isinstance(p, TextAnnotation) and "\u00b7" in p.text and len(p.text) < 12
        ]
        assert len(dots) == 1

    def test_caption_present_when_provided(self):
        result = build_abbreviated_column(
            total=128, n_shown=2, x=0.0, caption="128 items total",
        )
        captions = [
            p for p in result.primitives
            if isinstance(p, TextAnnotation) and "128" in p.text
        ]
        assert len(captions) == 1
        assert captions[0].anchor == "middle"

    def test_no_caption_when_empty(self):
        result = build_abbreviated_column(total=64, n_shown=2, x=0.0)
        annotations = [p for p in result.primitives if isinstance(p, TextAnnotation)]
        # Only the dots separator, no caption
        assert len(annotations) == 1

    def test_custom_labels(self):
        result = build_abbreviated_column(
            total=32, n_shown=2, x=0.0, n_closing=1,
            label_fn=lambda i: f"Expert {i + 1}",
            closing_label_fn=lambda j, tot: f"Expert {tot}",
            id_prefix="exp",
        )
        actives = [p for p in result.primitives if isinstance(p, Cuboid)]
        assert actives[0].label == "Expert 1"
        assert actives[1].label == "Expert 2"

    def test_column_center_x(self):
        result = build_abbreviated_column(
            total=64, n_shown=2, x=5.0, block_w=2.0,
        )
        assert result.column_center_x == 6.0  # 5.0 + 2.0 / 2

    def test_y_extent_ordering(self):
        result = build_abbreviated_column(total=64, n_shown=3, x=0.0)
        bot, top = result.y_extent
        assert top > bot

    def test_primitive_count(self):
        # n_shown=3 active + 1 dots + n_closing=2 ghosts = 6 primitives (no caption)
        result = build_abbreviated_column(
            total=100, n_shown=3, x=0.0, n_closing=2,
        )
        assert len(result.primitives) == 6

    def test_primitive_count_with_caption(self):
        # 3 active + 1 dots + 2 ghosts + 1 caption = 7
        result = build_abbreviated_column(
            total=100, n_shown=3, x=0.0, n_closing=2, caption="100 total",
        )
        assert len(result.primitives) == 7

    def test_ghost_ids(self):
        result = build_abbreviated_column(
            total=128, n_shown=2, x=0.0, n_closing=2, id_prefix="item",
        )
        ghost_ids = [
            p.id for p in result.primitives if isinstance(p, GhostBlock)
        ]
        assert "item_last_0" in ghost_ids
        assert "item_last_1" in ghost_ids

    def test_default_labels(self):
        result = build_abbreviated_column(
            total=128, n_shown=2, x=0.0, n_closing=2,
        )
        actives = [p for p in result.primitives if isinstance(p, Cuboid)]
        assert actives[0].label == "#1"
        assert actives[1].label == "#2"
        ghosts = [p for p in result.primitives if isinstance(p, GhostBlock)]
        labels = sorted(g.label for g in ghosts)
        assert "#127" in labels
        assert "#128" in labels
