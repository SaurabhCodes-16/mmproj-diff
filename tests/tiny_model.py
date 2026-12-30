"""Tiny models with random weights: both engines can run them, nothing is downloaded."""
import json
import sys
from pathlib import Path

import torch
from transformers import (Qwen2VLImageProcessor, Qwen3VLConfig, Qwen3VLForConditionalGeneration, SmolVLMConfig,
                          SmolVLMForConditionalGeneration, SmolVLMImageProcessor)


def smolvlm():
    config = SmolVLMConfig(
        vision_config=dict(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                           image_size=64, patch_size=8, hidden_act="gelu_pytorch_tanh"),
        text_config=dict(model_type="llama", hidden_size=96, intermediate_size=96, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=2, vocab_size=64, pad_token_id=0),
        scale_factor=2, image_token_id=1, pad_token_id=0)
    return (SmolVLMForConditionalGeneration(config),
            SmolVLMImageProcessor(size={"longest_edge": 128}, max_image_size={"longest_edge": 64}))


def qwen3vl():
    config = Qwen3VLConfig(
        vision_config=dict(hidden_size=64, intermediate_size=128, depth=4, num_heads=4, patch_size=16,
                           num_position_embeddings=64, out_hidden_size=96, deepstack_visual_indexes=[1, 2],
                           hidden_act="gelu_pytorch_tanh"),
        text_config=dict(hidden_size=96, intermediate_size=96, num_hidden_layers=1, num_attention_heads=2,
                         num_key_value_heads=2, head_dim=48, vocab_size=64, pad_token_id=0, rms_norm_eps=1e-6,
                         rope_scaling={"rope_type": "default", "mrope_section": [8, 8, 8]}),
        image_token_id=1, video_token_id=2, vision_start_token_id=3, vision_end_token_id=4)
    # The same settings as the real Qwen3-VL processor files.
    return (Qwen3VLForConditionalGeneration(config),
            Qwen2VLImageProcessor(min_pixels=65536, max_pixels=16777216, patch_size=16, temporal_patch_size=2,
                                  merge_size=2, image_mean=[0.5] * 3, image_std=[0.5] * 3))


def make(out: Path, seed: int = 0, family: str = "smolvlm") -> None:
    torch.manual_seed(seed)
    model, processor = {"smolvlm": smolvlm, "qwen3vl": qwen3vl}[family]()
    model = model.float()
    # The default init is so small that attention is almost flat and faults would hide. Use healthy sizes.
    with torch.no_grad():
        for name, p in model.model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.normal_(1.0, 0.1)
            elif name.endswith("bias"):
                p.normal_(0.0, 0.1)
            elif "patch_embed" in name:
                p.normal_(0.0, 1.0 / p[0].numel() ** 0.5)
            else:
                p.normal_(0.0, 1.5 / p.shape[-1] ** 0.5)
    model.save_pretrained(out)
    processor.save_pretrained(out)
    # The converter reads the architecture from here.
    assert json.loads((out / "config.json").read_text())["architectures"] == [type(model).__name__]


if __name__ == "__main__":
    make(Path(sys.argv[1]), family=sys.argv[2])
