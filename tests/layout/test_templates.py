"""Tests for the macro layout and architecture templates."""

import pytest
from neuraldraft.ingestors.graph import Edge, LogicalGraph, Node, NodeType
from neuraldraft.layout.macro import MacroLayout
from neuraldraft.layout.micro import MicroLayout
from neuraldraft.styles.base import get_style
from neuraldraft.core.primitives import Cuboid, Stack, FlowArrow


def _linear_graph(n: int) -> LogicalGraph:
    g = LogicalGraph()
    prev_id = None
    for i in range(n):
        nid = f"node_{i}"
        g.add_node(Node(id=nid, type=NodeType.LINEAR, label=f"Layer {i}",
                        meta={"hidden_size": 256}))
        if prev_id is not None:
            g.add_edge(Edge(src=prev_id, dst=nid))
        prev_id = nid
    return g


def _transformer_graph(num_layers: int) -> LogicalGraph:
    g = LogicalGraph()
    g.add_node(Node(id="embedding", type=NodeType.EMBEDDING, label="Embed",
                    meta={"hidden_size": 768}))
    g.add_node(Node(id="block", type=NodeType.ATTENTION, label="Block",
                    meta={"hidden_size": 768, "repeat": num_layers, "abbreviated": True}))
    g.add_node(Node(id="head", type=NodeType.OUTPUT_HEAD, label="Head",
                    meta={"hidden_size": 768}))
    g.add_edge(Edge(src="embedding", dst="block"))
    g.add_edge(Edge(src="block", dst="head"))
    return g


class TestMacroLayout:
    def test_linear_graph_produces_cuboids(self):
        g = _linear_graph(4)
        style = get_style("paper_isometric")
        scene = MacroLayout(style, abbreviate_layers=False).layout(g)
        cuboids = [p for p in scene.primitives if isinstance(p, Cuboid)]
        assert len(cuboids) == 4

    def test_linear_graph_x_increases(self):
        g = _linear_graph(3)
        style = get_style("paper_isometric")
        scene = MacroLayout(style, abbreviate_layers=False).layout(g)
        cuboids = [p for p in scene.primitives if isinstance(p, Cuboid)]
        xs = [c.x for c in cuboids]
        assert xs == sorted(xs)

    def test_arrows_created(self):
        g = _linear_graph(3)
        style = get_style("paper_isometric")
        scene = MacroLayout(style, abbreviate_layers=False).layout(g)
        arrows = scene.arrows()
        assert len(arrows) == 2  # 3 nodes → 2 edges

    def test_abbreviated_block_becomes_stack(self):
        g = _transformer_graph(32)
        style = get_style("paper_isometric")
        scene = MacroLayout(style, abbreviate_layers=True).layout(g)
        stacks = [p for p in scene.primitives if isinstance(p, Stack)]
        assert len(stacks) == 1
        assert stacks[0].repeat_n == 32


class TestMicroLayout:
    def test_transformer_node_produces_many_blocks(self):
        node = Node(id="block", type=NodeType.ATTENTION, label="Transformer Block",
                    meta={"hidden_size": 768})
        style = get_style("paper_isometric")
        scene = MicroLayout(style, pre_ln=True).layout(node)
        cuboids = scene.cuboids()
        assert len(cuboids) >= 7  # at least 7 sub-modules for Pre-LN

    def test_post_ln_also_has_many_blocks(self):
        node = Node(id="block", type=NodeType.ATTENTION, label="Block")
        style = get_style("paper_isometric")
        scene = MicroLayout(style, pre_ln=False).layout(node)
        cuboids = scene.cuboids()
        assert len(cuboids) >= 7

    def test_generic_node_produces_one_block(self):
        node = Node(id="misc", type=NodeType.UNKNOWN, label="Unknown Layer")
        style = get_style("paper_isometric")
        scene = MicroLayout(style).layout(node)
        assert len(scene.cuboids()) == 1


class TestTemplates:
    def test_transformer_template(self):
        from neuraldraft.layout.templates.transformer import build
        g = _transformer_graph(8)
        scene = build(g, get_style("paper_isometric"))
        assert len(scene.primitives) > 0

    def test_vae_template_from_dims(self):
        from neuraldraft.layout.templates.vae import build_from_dims
        scene = build_from_dims([512, 256, 128], 64, get_style("paper_isometric"))
        cuboids = scene.cuboids()
        # 3 encoder + 1 bottleneck + 3 decoder = 7
        assert len(cuboids) == 7

    def test_unet_template(self):
        from neuraldraft.layout.templates.unet import build_from_levels
        scene = build_from_levels(3, 64, get_style("paper_isometric"))
        ids = {p.id for p in scene.primitives if hasattr(p, "id") and p.id}
        assert "bottleneck" in ids
        assert "enc_0" in ids
        assert "dec_0" in ids

    def test_moe_template(self):
        from neuraldraft.layout.templates.moe import build_from_params
        scene = build_from_params(num_experts=6, top_k=2, style=get_style("paper_isometric"))
        ids = {p.id for p in scene.primitives if hasattr(p, "id") and p.id}
        assert "router" in ids
        assert "expert_0" in ids
        assert "combine" in ids

    def test_moe_template_abbreviated(self):
        """Large expert count uses abbreviated column: active top, dots, ghost bottom, caption."""
        from neuraldraft.layout.templates.moe import build_from_params, _MAX_SHOWN_EXPERTS
        from neuraldraft.core.primitives import Cuboid, GhostBlock, TextAnnotation
        num_experts = 128
        assert num_experts > _MAX_SHOWN_EXPERTS
        scene = build_from_params(num_experts=num_experts, top_k=2, style=get_style("paper_isometric"))
        ids = {p.id for p in scene.primitives if hasattr(p, "id") and p.id}

        # Active expert blocks at top
        assert "expert_0" in ids
        assert "expert_1" in ids
        # Core flow nodes
        assert "router" in ids
        assert "combine" in ids
        # Closing ghost experts at bottom
        assert "expert_last_0" in ids
        assert "expert_last_1" in ids
        # Should NOT have all 128 individual blocks
        assert "expert_64" not in ids
        assert "expert_ellipsis" not in ids

        # Exactly 2 TextAnnotations: dots separator + caption below
        annotations = scene.annotations()
        assert len(annotations) == 2
        dot_ann = next((a for a in annotations if "·" in a.text and len(a.text) < 12), None)
        caption_ann = next((a for a in annotations if "128" in a.text), None)
        assert dot_ann is not None, "dots separator annotation missing"
        assert caption_ann is not None, "count caption annotation missing"
        assert "top-2" in caption_ann.text
        assert caption_ann.anchor == "middle"

        # Active experts must be visually ABOVE (higher y in 3D) the ghost experts
        e0 = next(p for p in scene.primitives if isinstance(p, Cuboid) and p.id == "expert_0")
        g0 = next(p for p in scene.primitives if isinstance(p, GhostBlock) and p.id == "expert_last_0")
        assert e0.y > g0.y, "E1 active should have higher y (top of screen) than ghost closer"

    def test_mmdit_template(self):
        from neuraldraft.layout.templates.mmdit import build_from_params
        scene = build_from_params(num_joint_layers=4, style=get_style("paper_isometric"))
        ids = {p.id for p in scene.primitives if hasattr(p, "id") and p.id}
        assert "text_embed" in ids
        assert "img_embed" in ids
        assert "output" in ids

    def test_deepseek_v3_template(self):
        from neuraldraft.layout.templates.deepseek_v3 import build_from_params
        scene = build_from_params(style=get_style("paper_isometric"))
        ids = {p.id for p in scene.primitives if hasattr(p, "id") and p.id}
        assert "embedding" in ids
        assert "mla" in ids
        assert "router" in ids
        assert "combine" in ids
        assert "head" in ids

    def test_deepseek_v3_has_shared_expert(self):
        from neuraldraft.layout.templates.deepseek_v3 import build_from_params
        scene = build_from_params(num_shared_experts=1, style=get_style("paper_isometric"))
        ids = {p.id for p in scene.primitives if hasattr(p, "id") and p.id}
        assert "shared_expert_0" in ids

    def test_deepseek_v3_abbreviated_experts(self):
        from neuraldraft.layout.templates.deepseek_v3 import build_from_params
        scene = build_from_params(num_experts=256, top_k=8, style=get_style("paper_isometric"))
        annotations = scene.annotations()
        assert any("256" in a.text for a in annotations)

    def test_deepseek_v3_build_from_graph(self):
        from neuraldraft.layout.templates.deepseek_v3 import build
        g = LogicalGraph()
        g.add_node(Node(id="block", type=NodeType.ATTENTION, label="Block",
                        meta={"num_experts": 64, "num_experts_per_tok": 4}))
        scene = build(g, get_style("paper_isometric"))
        assert len(scene.primitives) > 0

    def test_qwen_vl_template(self):
        from neuraldraft.layout.templates.qwen_vl import build_from_params
        scene = build_from_params(style=get_style("paper_isometric"))
        ids = {p.id for p in scene.primitives if hasattr(p, "id") and p.id}
        assert "img_input" in ids
        assert "vit_encoder" in ids
        assert "adapter" in ids
        assert "text_input" in ids
        assert "text_embed" in ids
        assert "concat" in ids
        assert "llm_decoder" in ids
        assert "head" in ids

    def test_qwen_vl_has_stacks(self):
        from neuraldraft.layout.templates.qwen_vl import build_from_params
        from neuraldraft.core.primitives import Stack
        scene = build_from_params(
            num_vit_layers=24, num_llm_layers=32,
            style=get_style("paper_isometric"),
        )
        stacks = [p for p in scene.primitives if isinstance(p, Stack)]
        assert len(stacks) == 2  # ViT + LLM

    def test_qwen_vl_build_from_graph(self):
        from neuraldraft.layout.templates.qwen_vl import build
        g = LogicalGraph()
        g.add_node(Node(id="config", meta={"num_vit_layers": 12, "num_llm_layers": 24}))
        scene = build(g, get_style("paper_isometric"))
        assert len(scene.primitives) > 0

    def test_encoder_decoder_template(self):
        from neuraldraft.layout.templates.encoder_decoder import build_from_params
        scene = build_from_params(4, 3, 512, style=get_style("paper_isometric"))
        ids = {p.id for p in scene.primitives if hasattr(p, "id") and p.id}
        assert "encoder_stack" in ids
        assert "decoder_stack" in ids
        assert "encoder_memory" in ids

    def test_hybrid_moe_template(self):
        from neuraldraft.layout.templates.hybrid_moe import build_from_params
        scene = build_from_params(
            dense_layers=8,
            moe_layers=24,
            num_experts=16,
            top_k=2,
            style=get_style("paper_isometric"),
        )
        ids = {p.id for p in scene.primitives if hasattr(p, "id") and p.id}
        assert "dense_stack" in ids
        assert "router" in ids
        assert "moe_stack" in ids

    def test_video_diffusion_template(self):
        from neuraldraft.layout.templates.video_diffusion import build_from_params
        scene = build_from_params(num_layers=6, style=get_style("paper_isometric"))
        ids = {p.id for p in scene.primitives if hasattr(p, "id") and p.id}
        assert "video_latents" in ids
        assert "spatial_attn" in ids
        assert "temporal_attn" in ids

    def test_ssm_hybrid_template(self):
        from neuraldraft.layout.templates.ssm_hybrid import build_from_params
        scene = build_from_params(ssm_layers=12, attention_layers=4, style=get_style("paper_isometric"))
        ids = {p.id for p in scene.primitives if hasattr(p, "id") and p.id}
        assert "ssm_mixer" in ids
        assert "attention_refresh" in ids
