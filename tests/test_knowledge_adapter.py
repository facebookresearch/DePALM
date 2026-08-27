from types import SimpleNamespace

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from depalm.models.adapters.knowledge import KnowledgeAdapter, Qwen3KnowledgeInjectionAdapter
from depalm.models.qwen3_vl import RegisteredKnowledgeState


def test_qpmapper_outputs_sixteen_tokens():
    adapter = KnowledgeAdapter(
        teacher_dim=80,
        student_dim=64,
        num_tokens=16,
        adapter_dim=32,
        num_layers=1,
        num_heads=4,
        dropout=0,
    )
    assert adapter(torch.randn(2, 49, 80)).shape == (2, 16, 64)


def test_qwen3_mid_layer_injection_preserves_logits_and_has_gradient():
    qwen_config = Qwen3Config(
        vocab_size=101,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        use_cache=False,
    )
    model = Qwen3ForCausalLM(qwen_config)
    source = RegisteredKnowledgeState((1, 80))
    source.store(torch.randn(2, 7, 80))
    feat_extractor = SimpleNamespace(hidden_states=[source])
    adapter_config = SimpleNamespace(
        knowledge_adapter=SimpleNamespace(
            num_knowledge_tokens=3,
            adapter_dim=32,
            num_layers=1,
            num_heads=4,
            dropout=0,
            inject_layer=1,
        )
    )
    injected = Qwen3KnowledgeInjectionAdapter(adapter_config, model.model, feat_extractor)
    model.model = injected
    input_ids = torch.randint(0, 101, (2, 9))
    labels = input_ids.clone()
    labels[:, :4] = -100
    output = model(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        labels=labels,
        use_cache=False,
    )
    output.loss.backward()
    assert output.logits.shape == (2, 9, 101)
    assert injected.adapter_connector.in_proj.weight.grad.norm() > 0
