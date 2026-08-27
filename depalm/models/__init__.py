# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Model registries with optional legacy DePALM backends."""

from functools import partial

from transformers import LlamaConfig, LlamaForCausalLM, LlamaTokenizer

from .adapters.common import apply_adapter_transformers
from .adapters.knowledge import build_qwen3_knowledge_adapter
from .llm import (
    LlamaWrapper,
    OptWrapper,
    autoload_model_text,
    autoload_tokenizer,
    load_qwen3_model,
    load_qwen3_tokenizer,
)
from .qwen3_vl import build_qwen3_vl_extractor, load_qwen3_vl_teacher


TOKENIZER_LOADERS = {
    "opt": autoload_tokenizer,
    "llama": partial(autoload_tokenizer, tokenizerCls=LlamaTokenizer),
    "vicuna": autoload_tokenizer,
    "qwen3": load_qwen3_tokenizer,
}

LLM_LOADERS = {
    "opt": partial(autoload_model_text, wrapper_cls=OptWrapper),
    "llama": partial(
        autoload_model_text,
        wrapper_cls=LlamaWrapper,
        configCls=LlamaConfig,
        modelCls=LlamaForCausalLM,
    ),
    "vicuna": partial(autoload_model_text, wrapper_cls=LlamaWrapper),
    "qwen3": load_qwen3_model,
}

ADAPTATER_LOADERS = {
    "*": {},
    "qwen3": {"knowledge_tokens": build_qwen3_knowledge_adapter},
}

FEAT_LOADERS = {"qwen3_vl": load_qwen3_vl_teacher}
EXTRACTOR_LOADERS = {"qwen3_vl": build_qwen3_vl_extractor}

# Keep upstream backends available when their optional dependencies are installed.
try:
    from .adapters.prefix_tokens import (
        CrossAttentionAdapter,
        PrefixTokensInnerLayersAdapter,
        PrefixTokensL0Adapter,
    )

    ADAPTATER_LOADERS["*"].update({
        "prefix_tokens_inner_layers": apply_adapter_transformers(PrefixTokensInnerLayersAdapter),
        "prefix_tokens_l0": apply_adapter_transformers(PrefixTokensL0Adapter),
        "cross_attention": apply_adapter_transformers(CrossAttentionAdapter),
    })
except ImportError:
    pass

try:
    from .perceptual.vision import (
        autoload_openclip_model,
        autoload_timm_model,
        autoload_transformers_model,
        load_ast_model,
        load_dinov2,
        load_dummy_disabled_model,
    )
    from .extractors import ASTExtractor, DinoV2Extractor, NFNetExtractor, VisVitExtractor

    FEAT_LOADERS.update({
        "timm_vit": autoload_timm_model,
        "openclip": autoload_openclip_model,
        "transformers": autoload_transformers_model,
        "dinov2": load_dinov2,
        "ast": load_ast_model,
        "disabled": load_dummy_disabled_model,
    })
    EXTRACTOR_LOADERS.update({
        "timm_vit": VisVitExtractor,
        "openclip": VisVitExtractor,
        "transformers": VisVitExtractor,
        "dinov2": DinoV2Extractor,
        "ast": ASTExtractor,
        "disabled": DisabledExtractor,
    })
except ImportError:
    pass

try:
    from .perceptual.mavil import load_mavil_base_model
    from .extractors import MavilExtractor

    FEAT_LOADERS["mavil"] = load_mavil_base_model
    EXTRACTOR_LOADERS["mavil"] = MavilExtractor
except ImportError:
    pass

try:
    from .perceptual.audio import CLAPExtractor, load_clap_model

    FEAT_LOADERS["clap"] = load_clap_model
    EXTRACTOR_LOADERS["clap"] = CLAPExtractor
except ImportError:
    pass

try:
    from .perceptual.video import TimeSFormerExtractor, load_timesformer_model

    FEAT_LOADERS["timesformer"] = load_timesformer_model
    EXTRACTOR_LOADERS["timesformer"] = TimeSFormerExtractor
except ImportError:
    pass
