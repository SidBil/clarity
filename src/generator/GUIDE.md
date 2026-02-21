# src/generator/ — Generator Model and Prompts (Section 4)

This module defines the generator — the model that produces simplified text. It handles model loading, QLoRA configuration, instruction formatting, and candidate generation for the distillation pipeline.

At inference time, the generator runs a **single forward pass**. All quality comes from training (distillation + contrastive fine-tuning), not from runtime loops.

---

## Files to Create

### `__init__.py`
- Export `Generator`, `load_generator`, prompt-building functions.

### `model.py`
- **Purpose:** Define the `Generator` class wrapping the base model with QLoRA adapters.
- **Responsibilities:**
  - Load the base model (Flan-T5-XL, LLaMA 3.1 8B, or Mistral 7B) with 4-bit quantization via `bitsandbytes`.
  - Apply LoRA adapters via `peft`:
    ```python
    LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM  # or CAUSAL_LM for decoder-only
    )
    ```
  - `generate()` method for single-pass inference.
  - `generate_candidates()` method for batch candidate generation at varied temperatures (Step 3).
  - `save_adapter()` / `load_adapter()` for checkpoint management.
  - `merge_and_save()` for merging LoRA adapters into base model for production deployment.
- **Dependencies:** `transformers`, `peft`, `bitsandbytes`, `torch`

### `prompts.py`
- **Purpose:** Define instruction templates for the generator.
- **8–10 different phrasings** of the same instruction (prevents overfitting to surface form):

  **Flan-T5 format (variant 1):**
  ```
  Simplify the following text to make it easier to understand.
  Keep all information from the original. Do not remove any facts,
  numbers, or named entities. Use shorter sentences.

  Original: {source}
  Simplified:
  ```

  **Chat model format (variant 2):**
  ```
  [INST] Rewrite the following in simpler language.
  Rules: keep ALL information, preserve numbers and names exactly,
  split long sentences, replace technical words with common alternatives.

  Text: {source} [/INST]
  ```

- **Specialized re-generation prompts** (for rule-based safety net triggers):
  - Negation prompt: instructs preservation of negation
  - Entity/number prompt: lists specific missing items to preserve
  - Conditional prompt: instructs preservation of if-then structure

### `candidate_generator.py`
- **Purpose:** Step 3 of the pipeline — generate 12 candidates per source at varied temperatures.
- **Responsibilities:**
  - Accept the full training corpus as input.
  - Generate 12 candidates per source at temperatures: [0.3, 0.4, 0.5, 0.5, 0.6, 0.6, 0.7, 0.7, 0.8, 0.8, 0.9, 0.9]
  - Use vLLM for efficient batched generation.
  - Save all outputs to `data/candidates/raw_candidates.jsonl`.
  - **Compute time:** ~30–40 hours on a single A100. Run once and cache.
- **Diversity tip:** If candidates at low temperature are near-duplicates, widen range to 0.3–1.0 and add `repetition_penalty=1.1`.
- **Dependencies:** `vllm`

### `utils.py`
- **Purpose:** Shared utility functions.
- Tokenization helpers for different model architectures.
- Input truncation logic (512 tokens for Flan-T5, 1024 for LLaMA).
- Output length management (max 256 tokens).
- Sliding window chunking for inputs > 400 tokens.
- Batch generation helpers.

---

## No Iterative Refinement at Inference Time

An earlier architecture version included an iterative refinement loop (generate → evaluate → revise → repeat). This was discarded because:
- It imposes latency on every inference request.
- It adds infrastructure complexity (evaluator must be served alongside generator).
- Best-of-N distillation during training achieves the same or better quality by doing the search once.

The generator now produces final output in a **single forward pass**. The only post-generation step is the thin rule-based safety net (`src/postprocessing/`).
