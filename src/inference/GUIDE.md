# src/inference/ — Single-Pass Inference Serving (Section 6.1)

This module handles production inference. The pipeline at inference time is simple: **single forward pass through the trained model → rule-based safety net → output.** No evaluator, no refinement loop, no multiple passes.

All quality comes from training (distillation + contrastive fine-tuning). Inference-time complexity is a cost paid forever on every request. Training-time complexity is paid once.

---

## Files to Create

### `__init__.py`
- Export `SimplificationService`, `simplify`, `serve`.

### `server.py`
- **Purpose:** REST API endpoint for the simplification service.
- **Responsibilities:**
  - Load the trained generator (LoRA adapters merged into base, AWQ quantized).
  - Load spaCy model for rule-based checks.
  - Accept simplification requests (sentence or document).
  - Run: `generate → rule_based_check → return`.
  - Return simplified text + metadata (which safety net checks fired, latency).
  - Expose via FastAPI or as an OpenAI-compatible API endpoint via vLLM.

### `engine.py`
- **Purpose:** vLLM-based inference engine.
- **Responsibilities:**
  ```python
  from vllm import LLM, SamplingParams

  llm = LLM(
      model='./checkpoints/final-model',
      quantization='awq',
      max_model_len=1024,
  )
  params = SamplingParams(temperature=0.2, max_tokens=256)

  def simplify(source_text):
      prompt = build_instruction_prompt(source_text)
      output = llm.generate([prompt], params)[0].outputs[0].text
      output = rule_based_check(source_text, output)
      return output
  ```
  - **Temperature 0.2** at inference: lower temperature produces more deterministic, conservative simplifications, reducing hallucination risk. Higher temperature available as an option for more aggressive simplification.
  - **AWQ quantization** (Activation-aware Weight Quantization): reduces model memory ~4x with negligible quality loss. Allows a 7B model to serve from a single T4 16GB GPU.
  - Expected throughput: ~3,000–5,000 tokens/second on A10G → **under 500ms latency** for typical sentence inputs.

### `monitoring.py`
- **Purpose:** Production monitoring and alerting.
- **Metrics to track (time-series dashboard):**
  - Mean faithfulness score per hour: alert if < 0.80
  - Mean FKGL reduction per hour: alert if < 1.0 grade levels
  - Fraction of outputs triggering rule-based fallback: alert if > 15%
  - P95 latency per request: alert if > 3 seconds for sentence-level
- **Log evaluator scores** for every request. Note: the evaluator scores here are computed periodically on a sample of production traffic for monitoring, NOT on every request in the hot path.

### `batch.py`
- **Purpose:** Batch inference for offline processing of large document collections.
- Accept a directory of documents or JSONL file.
- Process in parallel batches via vLLM's built-in batching.
- Write results with metadata.

---

## What Does NOT Run at Inference Time

- **The evaluator.** It is a training tool only. Including it in the inference loop would add ~100ms+ per request and require a second GPU.
- **Iterative refinement.** No multi-pass generation. One forward pass only.
- **Candidate generation/selection.** This happens during training (Steps 3–4).

The only non-trivial inference-time computation beyond the forward pass is spaCy parsing for the rule-based safety net (<10ms).

## Hardware for Inference

| Setup | GPU | Cost | Latency |
|-------|-----|------|---------|
| Minimum | 1x T4 16GB (with AWQ) | ~$0.75/hr | <1s sentence-level |
| Recommended | 1x A10G 24GB | ~$2/hr | <500ms sentence-level |

## Deployment Options

1. **vLLM OpenAI-compatible server:** `python -m vllm.entrypoints.openai.api_server --model ./checkpoints/final-model --quantization awq --port 8000`
2. **Custom FastAPI wrapper:** For additional business logic, document-level handling, caching.
3. **Docker container:** See `deployment/GUIDE.md`.
