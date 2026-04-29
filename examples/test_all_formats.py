"""Test all output formats: SVG, PNG, and PDF.

Renders the same MoE routing diagram (8 experts, top-2) in all three formats
using the NeuralDraft Visualizer API.  Each file is written to examples/output/.

Usage:
    python examples/test_all_formats.py
"""

import os
import sys

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------------------------------
# Build the scene once
# --------------------------------------------------------------------------
from neuraldraft.layout.templates.moe import build_from_params
from neuraldraft.styles.base import get_style
import neuraldraft as nd

style = get_style("paper_isometric")
scene = build_from_params(num_experts=8, top_k=2, style=style)

# --------------------------------------------------------------------------
# Helper: render to a given path and report file size + format probe
# --------------------------------------------------------------------------

def render_and_report(path: str, label: str) -> None:
    viz = nd.Visualizer(
        style="paper_isometric",
        canvas_width=1400,
        canvas_height=800,
    )
    viz.draw_scene(scene)

    # Override the projection origin to match the standalone example layout
    # (Visualizer.save() uses canvas_width/2 as origin, but the scene was
    # built for origin_u=120; use a fresh renderer instead for exact control).
    from neuraldraft.core.backends.svg_backend import SvgCanvas
    from neuraldraft.core.backends.cairo_backend import CairoCanvas
    from neuraldraft.core.projection import ProjectionConfig, Projector
    from neuraldraft.core.renderer import Renderer

    ext = os.path.splitext(path)[1].lower()
    if ext == ".svg":
        canvas = SvgCanvas(width=1400, height=800)
    else:
        fmt = "pdf" if ext == ".pdf" else "png"
        canvas = CairoCanvas(width=1400, height=800, output_format=fmt)
        canvas.setup(path)

    projector = Projector(ProjectionConfig.isometric(scale=55, origin_u=120, origin_v=420))
    renderer = Renderer(canvas, projector)
    renderer.render(scene)
    canvas.save(path)

    size_kb = os.path.getsize(path) / 1024

    # Probe the file header to confirm the format
    with open(path, "rb") as fh:
        header = fh.read(8)

    if ext == ".svg":
        assert b"<svg" in header or b"<?xml" in header or b"<svg" in open(path).read(200).encode(), \
            f"{label}: missing <svg header — file may be corrupt"
        fmt_ok = "SVG confirmed (<svg tag present)"
    elif ext == ".pdf":
        assert header[:4] == b"%PDF", \
            f"{label}: missing %PDF header — file may be corrupt (got {header[:4]!r})"
        fmt_ok = f"PDF confirmed (%PDF header: {header[:8].decode('ascii', errors='replace')})"
    elif ext == ".png":
        PNG_SIG = b"\x89PNG\r\n\x1a\n"
        assert header == PNG_SIG, \
            f"{label}: missing PNG signature — file may be corrupt (got {header!r})"
        fmt_ok = "PNG confirmed (\\x89PNG signature)"

    print(f"  [{label:>4s}]  {path}  ({size_kb:.1f} KB)  —  {fmt_ok}")


# --------------------------------------------------------------------------
# Run all three formats
# --------------------------------------------------------------------------
FORMATS = [
    (os.path.join(OUTPUT_DIR, "moe_routing.svg"), "SVG"),
    (os.path.join(OUTPUT_DIR, "moe_routing.png"), "PNG"),
    (os.path.join(OUTPUT_DIR, "moe_routing.pdf"), "PDF"),
]

print("\nNeuralDraft — format output test")
print("=" * 60)
errors = []
for path, label in FORMATS:
    try:
        render_and_report(path, label)
    except Exception as exc:
        print(f"  [{label:>4s}]  FAILED: {exc}")
        errors.append((label, exc))

print("=" * 60)
if errors:
    print(f"\n{len(errors)} format(s) FAILED:")
    for label, exc in errors:
        print(f"  {label}: {exc}")
    sys.exit(1)
else:
    print(f"\nAll {len(FORMATS)} formats passed.\n")
