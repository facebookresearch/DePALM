#!/usr/bin/env python3
"""Audit text-only and VLM-direct baselines on one fixed DePALM VQA subset."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration

from depalm.data.data.data_base import DataSplit
from depalm.data.data.vqa import OkVqaDataset
from depalm.data.eval.vqa_accuracy import VQAAccuracyMetric


ANSWER_PROMPT = "Output only a short answer. Do not explain or use a complete sentence.\nQuestion: {question}\nAnswer:"


def load_subset(root, size, seed):
    random.seed(seed)
    return OkVqaDataset(
        split=DataSplit.VAL,
        root=root,
        max_rows=size,
        resize_image_size=224,
        random_augment=False,
        instructions=["{prompt}"],
        instruction_mode=0,
        split_multirow_train=False,
        transform=None,
        logger=None,
    )


def batches(dataset, batch_size):
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=lambda rows: rows)


def student_predictions(dataset, model_path, batch_size, max_new_tokens):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True
    ).cuda().eval()
    predictions = []
    for rows in tqdm(batches(dataset, batch_size), desc="text-only"):
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": ANSWER_PROMPT.format(question=row.input_text)}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for row in rows
        ]
        inputs = tokenizer(prompts, padding=True, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, use_cache=True, max_new_tokens=max_new_tokens)
        for ids, input_ids in zip(output, inputs.input_ids):
            predictions.append(tokenizer.decode(ids[len(input_ids):], skip_special_tokens=True).strip())
    return predictions


def vlm_predictions(dataset, model_path, batch_size, max_new_tokens):
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True
    ).cuda().eval()
    predictions = []
    for rows in tqdm(batches(dataset, batch_size), desc="vlm-direct"):
        conversations = [
            [{
                "role": "user",
                "content": [
                    {"type": "image", "image": row.original_features},
                    {"type": "text", "text": ANSWER_PROMPT.format(question=row.input_text)},
                ],
            }]
            for row in rows
        ]
        inputs = processor.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
            enable_thinking=False,
        ).to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, use_cache=True, max_new_tokens=max_new_tokens)
        trimmed = [ids[len(input_ids):] for ids, input_ids in zip(output, inputs.input_ids)]
        predictions.extend(text.strip() for text in processor.batch_decode(trimmed, skip_special_tokens=True))
    return predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="depalm-data/okvqa")
    parser.add_argument("--subset-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--mode", choices=["text_only", "vlm_direct"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--student", default="/root/autodl-pub-RTX4090-hdd-1/models/Qwen3-1.7B-Instruct")
    parser.add_argument("--teacher", default="/root/autodl-pub-RTX4090-hdd-1/models/Qwen3-VL-4B-Instruct")
    args = parser.parse_args()

    dataset = load_subset(args.root, args.subset_size, args.seed)
    if args.mode == "text_only":
        predictions = student_predictions(dataset, args.student, args.batch_size, args.max_new_tokens)
    else:
        predictions = vlm_predictions(dataset, args.teacher, args.batch_size, args.max_new_tokens)
    references = [dataset[index] for index in range(len(dataset))]
    metric = VQAAccuracyMetric()
    metrics, info = metric.compute(references, predictions)
    scores = metric.score_samples(references, predictions)
    result = {
        "mode": args.mode,
        "dataset": "OK-VQA",
        "seed": args.seed,
        "subset_size": len(dataset),
        "metrics": metrics,
        "metric_info": info,
        "samples": [
            {
                "question_id": row.question_id,
                "question": row.input_text,
                "answers": row.output_text_list,
                "prediction": prediction,
                "score": score,
            }
            for row, prediction, score in zip(references, predictions, scores)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
