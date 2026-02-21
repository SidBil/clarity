# configs/ — Training, Evaluation, and Deployment Configurations

All configuration files that parameterize the system. YAML files, version-controlled.

---

## Files to Create

### `model/`

#### `generator_flan_t5_xl.yaml`
- Generator config for Flan-T5-XL (recommended starting point).
- Model name, architecture (encoder-decoder), task type (SEQ_2_SEQ_LM), max input/output lengths, QLoRA params.

#### `generator_llama_8b.yaml`
- Generator config for LLaMA 3.1 8B Instruct.
- Task type: CAUSAL_LM, max_input_length: 1024, chat template format.

#### `generator_mistral_7b.yaml`
- Generator config for Mistral 7B Instruct v0.3.

#### `evaluator.yaml`
- Multi-headed evaluator config:
  ```yaml
  model:
    backbone: "microsoft/deberta-v3-large"
    nli_init: "facebook/bart-large-mnli"

  heads:
    faithfulness:
      type: "mlp"
      layers: 2
      output_range: [0, 1]
      loss_weight: 0.5
      contrastive_margin: 0.3
    readability:
      type: "mlp"
      layers: 2
      loss_weight: 0.3
      max_fkgl_delta: 9.0
    fluency:
      type: "mlp"
      layers: 2
      num_classes: 2
      loss_weight: 0.2

  training:
    freeze_backbone_epochs: 2
    unfreeze_top_n_layers: 6
    backbone_lr_multiplier: 0.1
    validation_target: 0.65  # Spearman on faithfulness
  ```

### `training/`

#### `step2_sft.yaml`
- SFT hyperparameters: LR 3e-4, cosine decay, warmup 10%, batch 16, grad_accum 4, epochs 3, eval every 500 steps on ASSET.

#### `step3_candidates.yaml`
- Candidate generation config: 12 candidates, temperatures [0.3–0.9], max_tokens 256, vLLM settings.

#### `step5_distillation.yaml`
- Distillation config: weighted loss, learning rate, epochs.

#### `step6_contrastive.yaml`
- Contrastive training config: margin 0.5, contrastive loss weight 0.2, negative generation methods.

#### `step7_human_feedback.yaml`
- Human feedback calibration config: DPO beta=0.1, learning_rate=5e-6, max_length=512.

### `evaluation/`

#### `eval_automated.yaml`
- Test sets, metric selection, BERTScore backbone, SARI implementation.

#### `eval_human.yaml`
- Prolific recruitment criteria, pay rate, QC thresholds, IAA targets.

### `data/`

#### `data_pipeline.yaml`
- Filter thresholds: compression ratio [0.6, 0.95], entailment threshold 0.65, min/max tokens [8, 150], edit distance floor 0.05, evaluator score bottom cutoff 0.3.

### `deployment/`

#### `inference.yaml`
- Production inference config:
  ```yaml
  inference:
    temperature: 0.2
    max_tokens: 256
    quantization: "awq"
    max_model_len: 1024

  serving:
    engine: "vllm"
    port: 8000

  monitoring:
    faithfulness_alert: 0.80
    fkgl_reduction_alert: 1.0
    fallback_rate_alert: 0.15
    p95_latency_alert_seconds: 3.0
  ```
