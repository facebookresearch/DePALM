#!/usr/bin/env python
"""Run phase-1 representation diagnostics on two images."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from depalm.models.adapters.knowledge import KnowledgeAdapter
from depalm.models.qwen3_vl import DEFAULT_EXTRACTION_PROMPT, Qwen3VLTeacher
from depalm.phase1.diagnostics import representation_diagnostics


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--wrong-image", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--teacher", default="/root/autodl-pub-RTX4090-hdd-1/models/Qwen3-VL-4B-Instruct")
    parser.add_argument("--source", choices=("vlm_decoder", "vision_encoder"), default="vlm_decoder")
    parser.add_argument("--source-layer", type=int, default=-1)
    parser.add_argument("--output", default="phase1_diagnostics.json")
    return parser.parse_args()


def load_adapter(checkpoint, teacher_dim, device):
    adapter = KnowledgeAdapter(
        teacher_dim=teacher_dim, student_dim=2048, num_tokens=16,
        adapter_dim=1024, num_layers=4, num_heads=8, dropout=0.1,
    ).to(device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    prefix = "adapter_connector."
    state = {key.split(prefix, 1)[1]: value for key, value in state.items() if prefix in key}
    adapter.load_state_dict(state, strict=True)
    return adapter.eval()


@torch.inference_mode()
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(args.teacher, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.teacher, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True
    ).to(device).eval()
    teacher = Qwen3VLTeacher(model, processor, DEFAULT_EXTRACTION_PROMPT).eval()
    correct_image = Image.open(args.image).convert("RGB")
    wrong_image = Image.open(args.wrong_image).convert("RGB")

    # Q1 and Q2 deliberately never enter the teacher API.
    questions = ("What objects are visible?", "What is written in the image?")
    h_q1 = teacher.extract_knowledge(correct_image, args.source, args.source_layer)
    raw_token_count = teacher.last_diagnostics.image_token_counts[0]
    h_q2 = teacher.extract_knowledge(correct_image, args.source, args.source_layer)
    h_wrong = teacher.extract_knowledge(wrong_image, args.source, args.source_layer)
    adapter = load_adapter(args.checkpoint, h_q1.shape[-1], device)
    z_q1 = adapter(h_q1)
    z_q2 = adapter(h_q2)
    z_wrong = adapter(h_wrong)

    result = {
        "knowledge_source": args.source,
        "source_layer": args.source_layer,
        "teacher_prompt": DEFAULT_EXTRACTION_PROMPT,
        "qa_questions_not_passed_to_teacher": list(questions),
        "raw_image_token_count": raw_token_count,
        "resampled_token_count": z_q1.shape[-2],
        "teacher_hidden_dim": h_q1.shape[-1],
        "student_hidden_dim": z_q1.shape[-1],
        "teacher_repeat_max_abs_diff": (h_q1 - h_q2).abs().max().item(),
        "query_independent_z_max_abs_diff": (z_q1 - z_q2).abs().max().item(),
        **representation_diagnostics(z_q1, z_wrong),
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
