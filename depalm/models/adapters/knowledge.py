"""Processed-knowledge resampling and mid-decoder token injection."""

import torch
from torch import nn

from ...utils.utility import ModuleWrapper, unwrap
from .common import TransformerFeatureExtractor, inner_padding_2d_attention_mask


class KnowledgeAdapter(nn.Module):
    """DePALM QPMapper followed by a two-layer cross-model projector."""

    def __init__(self, teacher_dim, student_dim, num_tokens=16, adapter_dim=1024,
                 num_layers=4, num_heads=8, dropout=0.1):
        super().__init__()
        self.num_tokens = num_tokens
        self.in_proj = nn.Linear(teacher_dim, adapter_dim)
        self.resampler = TransformerFeatureExtractor(
            embed_dim=adapter_dim,
            num_heads=num_heads,
            num_queries=num_tokens,
            n_input_tokens=1,
            num_layers=num_layers,
            dropout=dropout,
            bias=True,
            activation="gelu",
            embed_queries=True,
            is_causal=False,
        )
        self.projector = nn.Sequential(
            nn.Linear(adapter_dim, adapter_dim),
            nn.GELU(),
            nn.Linear(adapter_dim, student_dim),
        )
        self.last_output = None

    def forward(self, teacher_tokens):
        tokens = self.in_proj(teacher_tokens.float())
        tokens = self.resampler(tokens)
        tokens = self.projector(tokens)
        self.last_output = tokens
        return tokens


class Qwen3KnowledgeFlowLayer(ModuleWrapper):
    """One Qwen3 decoder block participating in explicit knowledge-token flow."""

    def __init__(self, layer, rotary_emb, num_tokens, inject=False, remove=False):
        super().__init__(layer)
        self.rotary_emb = rotary_emb
        self.num_tokens = num_tokens
        self.inject = inject
        self.remove = remove
        self._knowledge_tokens = None

    @property
    def attention_type(self):
        return self.base_module.attention_type

    def store_knowledge(self, knowledge_tokens):
        self._knowledge_tokens = knowledge_tokens

    def _expanded_kwargs(self, hidden_states, kwargs):
        seq_len = hidden_states.shape[1]
        position_embeddings = kwargs.get("position_embeddings")
        if position_embeddings is not None and position_embeddings[0].shape[-2] == seq_len:
            return kwargs
        attention_mask = kwargs.get("attention_mask")
        if attention_mask is not None:
            min_value = torch.finfo(attention_mask.dtype).min
            kwargs["attention_mask"] = inner_padding_2d_attention_mask(
                attention_mask,
                ((0, self.num_tokens), (0, self.num_tokens)),
                att_value=0,
                no_att_value=min_value,
                padding_mode="causal",
            )
        batch_size = hidden_states.shape[0]
        position_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
        position_ids = position_ids.expand(batch_size, -1)
        kwargs["position_ids"] = position_ids
        kwargs["cache_position"] = torch.arange(seq_len, device=hidden_states.device)
        kwargs["position_embeddings"] = self.rotary_emb(hidden_states, position_ids)
        return kwargs

    def forward(self, hidden_states, **kwargs):
        if kwargs.get("use_cache", False):
            raise ValueError("Phase-1 knowledge injection requires use_cache=False")
        if self.inject:
            if self._knowledge_tokens is None:
                raise RuntimeError("Knowledge tokens were not stored before Qwen3 decoder forward")
            knowledge = self._knowledge_tokens.to(hidden_states.device, hidden_states.dtype)
            if hidden_states.shape[0] != knowledge.shape[0]:
                if hidden_states.shape[0] % knowledge.shape[0] != 0:
                    raise ValueError("Cannot align knowledge-token batch with text batch")
                knowledge = knowledge.repeat_interleave(
                    hidden_states.shape[0] // knowledge.shape[0], dim=0
                )
            hidden_states = torch.cat((knowledge, hidden_states), dim=1)
        kwargs = self._expanded_kwargs(hidden_states, kwargs)
        output = self.base_module(hidden_states, **kwargs)
        if self.remove:
            output = output[:, self.num_tokens :, :]
        return output


class Qwen3KnowledgeInjectionAdapter(ModuleWrapper):
    """DePALM decoder adapter: H_I -> 16 Z_I tokens -> Qwen3 layer j+1."""

    def __init__(self, config, base_module, feat_extractor):
        super().__init__(base_module)
        self.config = config
        source_state = feat_extractor.hidden_states[0]
        teacher_dim = source_state.get_feature_shape()[-1]
        student_dim = unwrap(base_module).config.hidden_size
        kcfg = config.knowledge_adapter
        self.adapter_connector = KnowledgeAdapter(
            teacher_dim=teacher_dim,
            student_dim=student_dim,
            num_tokens=kcfg.num_knowledge_tokens,
            adapter_dim=kcfg.adapter_dim,
            num_layers=kcfg.num_layers,
            num_heads=kcfg.num_heads,
            dropout=kcfg.dropout,
        )
        self.source_state = source_state
        self.inject_layer = kcfg.inject_layer
        layers = unwrap(base_module).layers
        if not 0 <= self.inject_layer < len(layers) - 1:
            raise ValueError(
                f"inject_layer must be in [0, {len(layers)-2}], got {self.inject_layer}"
            )
        self.flow_layers = []
        for layer_id in range(self.inject_layer + 1, len(layers)):
            wrapped = Qwen3KnowledgeFlowLayer(
                layers[layer_id],
                rotary_emb=unwrap(base_module).rotary_emb,
                num_tokens=kcfg.num_knowledge_tokens,
                inject=layer_id == self.inject_layer + 1,
                remove=layer_id == len(layers) - 1,
            )
            layers[layer_id] = wrapped
            self.flow_layers.append(wrapped)

    def forward(self, *args, **kwargs):
        knowledge = self.adapter_connector(self.source_state.collected_feats)
        for layer in self.flow_layers:
            layer.store_knowledge(knowledge)
        return self.base_module(*args, **kwargs)


def build_qwen3_knowledge_adapter(config, model_text, feat_model):
    model_text.set_decoder(Qwen3KnowledgeInjectionAdapter(
        config, model_text.decoder, feat_model
    ))
    return model_text
