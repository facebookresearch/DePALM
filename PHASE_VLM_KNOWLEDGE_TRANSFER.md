# PHASE VLM KNOWLEDGE TRANSFER

## 结论摘要

本阶段已在官方 DePALM 模块化骨架上实现并验证完整 Qwen3-VL processed-knowledge transfer。16 样本 smoke 端到端 overfit（NLL 9.31 → 0.059，生成 VQA accuracy 97.5%），但固定 512 OK-VQA validation 的 256-sample adapter pilot 尚未显示显著 transfer gain。当前结果是工程链路有效、科学假设尚未被支持，不能把小幅波动解释为成功。

## 1. DePALM 原代码结构审计

- 复用了 `FeaturesDataset` / DataLoader、`DepalmTrainer`、metric evaluator、冻结 backbone、checkpoint/generation 逻辑。
- 复用了 `TransformerFeatureExtractor` 的 QPMapper 机制；新增 Qwen wrapper 只接入 loader registry 和 decoder wrapper。
- 修正了 checkpoint loader 对合法路径全局替换 `-` 的缺陷，并将 subset shuffle 改为 dataset-local `subset_seed`，保证跨方法逐样本配对。

## 2. 实际修改模块

- `depalm/models/qwen3_vl.py`: `Qwen3VLTeacher` / `Qwen3VLKnowledgeExtractor`。
- `depalm/models/llm.py`: `Qwen3Wrapper` 与 Qwen3 loader。
- `depalm/models/adapters/knowledge.py`: `KnowledgeAdapter` 与 inject=20 的显式 knowledge-token flow。
- `depalm/depalmodel.py`, `depalm/main.py`, `depalm/data/data/vqa.py`, configs, phase1 diagnostics/statistics and scripts.

## 3. Processed knowledge 定义

Teacher 是本地 `Qwen3-VL-4B-Instruct`，固定 prompt 为：`Analyze the image and internally represent all useful visual facts, including objects, attributes, visible text, spatial relations, actions, and scene information.` 不接收 QA question，不调用 generation。主路径调用完整 `Qwen3VLForConditionalGeneration(..., output_hidden_states=True, use_cache=False)`，取最后一层 language-decoder hidden state 中 `input_ids == image_token_id` 的位置。它不是 `get_image_features()`；后者只保留为 vision-feature baseline。

实测固定 224 输入：raw image-token count=300（不同图像会随网格变化），teacher dim=2560；重复同一图像 hidden state max abs diff=0.0，不同图像有明显距离。

## 4. Resampler / projector / injection

`H_I [N_image,2560] → Linear(2560,1024) → DePALM TransformerFeatureExtractor QPMapper (4 layers, 8 heads, 16 learned queries) → MLP(1024→1024→2048) = Z_I [16,2048]`。Student 为冻结 `Qwen3-1.7B-Instruct`；knowledge tokens 在 decoder block 20 后插入、经过 blocks 21–27 的显式 self-attention 后移除，不写入 FFN 权重。主配置只有 `model_text.adapter_connector.*` 可训练：30,994,432 / 6,189,385,216；Teacher 和 student 参数 requires_grad 均为 false。

## 5. Dataset audit

OK-VQA train=9009、val=5046；COCO train=82783、val=40504。固定 seed=42、512 validation IDs，使用相同短答案 prompt 和 VQA evaluator。Audit 结果：Text-only=11.37%，VLM Direct=57.15%，gap=45.78 percentage points，因此继续 OK-VQA，不切换 VQAv2。

## 6. 五组结果（固定 512 IDs）

| Method | Accuracy | Gain vs Text | Recovery |
|---|---:|---:|---:|
| Text-only | 11.37 | 0.00 | 0.000 |
| Vision Feature Transfer | 11.13 | -0.23 | -0.005 |
| MLLM Processed Knowledge | 12.19 | +0.82 | 0.018 |
| Wrong Image | 12.70 | +1.33 | 0.029 |
| VLM Direct | 57.15 | +45.78 | 1.000 |

Processed–Text paired bootstrap 95% CI: +0.82 pp, [-1.99, +3.67] pp. Processed–Vision: +1.05 pp, [-1.05, +3.24] pp. Processed–WrongImage: -0.51 pp, [-1.17, 0.00] pp. n=512, 10,000 resamples, seed=42. Full machine-readable output: `outputs/phase1_results_512_v2.json`.

## 7. Query independence and representation diagnostics

The teacher API has no question argument. On two deliberately different QA strings, same image produced `teacher_repeat_max_abs_diff=0.0` and `query_independent_z_max_abs_diff=0.0`. Diagnostics on the trained adapter: 16 projected tokens, dim 2048, mean projected norm 200.99, pairwise cosine 1.0, effective rank 10.93, correct/wrong projected distance 0.0253. The near-unit token similarity and tiny image distance indicate representation collapse toward a question/text-prior-compatible carrier; this is the leading bottleneck. It explains why Wrong Image is not below Processed and why gain recovery is only 1.8%.

## 8. 当前科学判断

- Q1: 当前实现没有证明 processed knowledge 能显著提高 frozen Qwen3-1.7B；+0.82 pp CI 跨 0。
- Q2: 当前实现没有证明 processed knowledge 明显优于 vision feature；差异 +1.05 pp，CI 跨 0。
- Q3: 对 VLM Direct visual gain 的恢复约 1.8%。

因此本阶段的正确结论是“链路和冻结/公平性协议已验证，但 adapter 表示发生塌缩，尚不能进入 source-layer/injection-layer sweep”。下一步应先检查 QPMapper 对长 image-token 序列的 carrier 保真度、projector 初始化/容量和注入后的 attention 使用，再重新跑相同协议。禁止把当前结果报告成成功 transfer。

## 9. 复现实验顺序与产物

- 环境：conda env `depalm`（Python 3.12，CUDA torch 2.5.1+cu124）；依赖快照见 `environment-phase1.yml`。
- Smoke: `outputs/phase1_smoke16_majority`；最终生成评估：`outputs/phase1_smoke16_majority_eval`。
- Fair pilot checkpoints/evals: `outputs/phase1_processed256*`, `outputs/phase1_vision256*`, `outputs/phase1_wrong256*`。
- Unit tests: `4 passed` (`tests/test_knowledge_adapter.py`, `tests/test_phase1_statistics.py`)。
- 本阶段未实现 source/injection sweep、cache、reuse、retrieval、LoRA 或 backbone fine-tuning。

## 10. 典型案例与限制

Smoke 中 16 样本可生成记忆答案，证明训练和 generation pipeline 正常；但 pilot 中 Processed 与 Wrong Image 的 aggregate 顺序不符合预期，属于机制诊断信号而不是成功案例。当前报告使用 256-sample training / 512-sample evaluation pilot，不声称 full-train 结果。
