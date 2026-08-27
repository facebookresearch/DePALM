"""Qwen3-VL teacher and query-independent knowledge extraction for DePALM."""

from dataclasses import dataclass
from typing import Sequence

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration




class RegisteredKnowledgeState:
    def __init__(self, feature_shape):
        self.collected_feats = None
        self._feature_shape = feature_shape

    def store(self, state):
        self.collected_feats = state

    def get_feature_shape(self):
        return self._feature_shape

DEFAULT_EXTRACTION_PROMPT = (
    "Analyze the image and internally represent all useful visual facts, including "
    "objects, attributes, visible text, spatial relations, actions, and scene information."
)


@dataclass
class KnowledgeExtractionDiagnostics:
    source: str
    source_layer: int
    image_token_counts: list[int]
    hidden_dim: int


class Qwen3VLTeacher(torch.nn.Module):
    """Frozen full Qwen3-VL model used strictly as an image-knowledge teacher."""

    def __init__(self, model, processor, prompt=DEFAULT_EXTRACTION_PROMPT):
        super().__init__()
        self.model = model
        self.processor = processor
        self.prompt = prompt
        self.last_diagnostics = None

    @property
    def hidden_size(self):
        return self.model.config.text_config.hidden_size

    @property
    def vision_hidden_size(self):
        return self.model.config.vision_config.out_hidden_size

    @property
    def device(self):
        return next(self.model.parameters()).device

    def _prepare_inputs(self, images):
        if isinstance(images, torch.Tensor):
            from PIL import Image

            images = [
                Image.fromarray(
                    image.detach().float().cpu().clamp(0, 1)
                    .permute(1, 2, 0).mul(255).byte().numpy()
                )
                for image in images
            ]
        elif not isinstance(images, Sequence):
            images = [images]
        conversations = [
            [{
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.prompt},
                ],
            }]
            for image in images
        ]
        inputs = self.processor.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        )
        return inputs.to(self.device)

    @staticmethod
    def _stack_equal_length(per_image_tokens):
        counts = [tokens.shape[0] for tokens in per_image_tokens]
        if len(set(counts)) != 1:
            raise ValueError(
                "Qwen3-VL produced different image-token counts in one batch. "
                "Use the fixed image resize configured for phase 1 or batch size 1."
            )
        return torch.stack(per_image_tokens), counts

    @torch.no_grad()
    def extract_knowledge(self, images, source="vlm_decoder", source_layer=-1):
        if source not in {"vlm_decoder", "vision_encoder"}:
            raise ValueError(f"Unsupported knowledge source: {source}")
        inputs = self._prepare_inputs(images)

        if source == "vision_encoder":
            image_features, _ = self.model.get_image_features(
                pixel_values=inputs.pixel_values,
                image_grid_thw=inputs.image_grid_thw,
            )
            knowledge, counts = self._stack_equal_length(list(image_features))
        else:
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
            hidden_states = outputs.hidden_states
            hidden_index = source_layer if source_layer < 0 else source_layer + 1
            selected = hidden_states[hidden_index]
            image_mask = inputs.input_ids.eq(self.model.config.image_token_id)
            per_image = [row[mask] for row, mask in zip(selected, image_mask)]
            knowledge, counts = self._stack_equal_length(per_image)

        knowledge = knowledge.detach()
        self.last_diagnostics = KnowledgeExtractionDiagnostics(
            source=source,
            source_layer=source_layer,
            image_token_counts=counts,
            hidden_dim=knowledge.shape[-1],
        )
        return knowledge

    def forward(self, images, source="vlm_decoder", source_layer=-1):
        return self.extract_knowledge(images, source=source, source_layer=source_layer)


class Qwen3VLKnowledgeExtractor(torch.nn.Module):
    """Adapts Qwen3VLTeacher to DePALM's feature-extractor abstraction."""

    def __init__(self, teacher, source="vlm_decoder", source_layer=-1, **_):
        super().__init__()
        self.teacher = teacher
        self.source = source
        self.source_layer = source_layer
        dim = teacher.hidden_size if source == "vlm_decoder" else teacher.vision_hidden_size
        self.hidden_states = [RegisteredKnowledgeState((1, dim))]

    @property
    def last_diagnostics(self):
        return self.teacher.last_diagnostics

    def forward(self, images):
        features = self.teacher.extract_knowledge(
            images,
            source=self.source,
            source_layer=self.source_layer,
        )
        self.hidden_states[0].store(features)
        return features.unsqueeze(0)


def load_qwen3_vl_teacher(model_cfg, config):
    processor = AutoProcessor.from_pretrained(
        model_cfg.name,
        local_files_only=model_cfg.local_files_only,
        trust_remote_code=False,
    )
    dtype = torch.bfloat16 if model_cfg.load_float16 else torch.float32
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_cfg.name,
        dtype=dtype,
        local_files_only=model_cfg.local_files_only,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    model.config.use_cache = False
    teacher = Qwen3VLTeacher(model, processor, prompt=model_cfg.teacher_prompt)
    return teacher, None


def build_qwen3_vl_extractor(teacher, **kwargs):
    cfg = teacher._global_config.feat_model
    return Qwen3VLKnowledgeExtractor(
        teacher,
        source=cfg.knowledge_source,
        source_layer=cfg.source_layer,
        **kwargs,
    )
