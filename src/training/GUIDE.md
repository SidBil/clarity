# src/training/ — 8-Step Training Pipeline (Section 5)

This module contains the training logic for the entire pipeline. The pipeline has **8 sequential steps** — Steps 1–7 are training, Step 8 is inference-time only (handled by `src/inference/`). Each step depends on outputs from previous steps. **Do not attempt to combine or parallelize dependent steps.**

---

## Files to Create

### `__init__.py`
- Standard package init.

### `step1_clean_data.py`
- **Purpose:** Step 1 — Clean and filter training data using the trained evaluator.
- **Runs after evaluator training (Phase 1).**
- Score all corpus pairs from `data/processed/` with the evaluator.
- Discard the bottom 30% by combined evaluator score.
- Output: the final training set (~450,000–500,000 pairs).
- **Note:** This is an additional layer on top of the initial three-stage filtering (compression, entailment, length) already applied in `src/data_pipeline/filter.py`.

### `step2_sft.py`
- **Purpose:** Step 2 — Supervised Fine-Tuning. Produces the baseline model.
- **Hyperparameters:**
  - Learning rate: 3e-4 with linear warmup over 10% of steps, then cosine decay
  - Batch size: 16 per GPU, gradient accumulation of 4 → effective batch 64
  - Max input length: 512 (Flan-T5) / 1024 (decoder-only)
  - Max output length: 256
  - Epochs: 3, early stopping on SARI from ASSET validation (via EASSE, every 500 steps)
- **Expected outcome:** SARI ~38–42 on ASSET test set. This is the baseline, not the final model.
- **Output:** `checkpoints/step2_sft/`

### `step3_generate_candidates.py`
- **Purpose:** Step 3 — Generate 12 candidates per training source at varied temperatures.
- **Orchestrates** `src/generator/candidate_generator.py`.
- Uses vLLM for efficient batched generation.
- **Temperatures:** [0.3, 0.4, 0.5, 0.5, 0.6, 0.6, 0.7, 0.7, 0.8, 0.8, 0.9, 0.9]
- **Output:** `data/candidates/raw_candidates.jsonl` (~6M sentences)
- **Compute:** ~30–40 hours on A100. Run once and cache permanently.

### `step4_score_candidates.py`
- **Purpose:** Step 4 — Score all candidates with the evaluator and keep top 2 per source.
- Load the trained evaluator from `checkpoints/evaluator/`.
- Score each candidate: `combined = 0.5 * faithfulness + 0.3 * readability + 0.2 * fluency`.
- Keep the **top 2 candidates per source**.
- **Output:** `data/candidates/scored_candidates.jsonl` and `data/candidates/top_candidates.jsonl`
- This dataset of top candidates is the **key training asset** of the entire pipeline.

### `step5_distillation.py`
- **Purpose:** Step 5 — Best-of-N Distillation. The major quality jump.
- Fine-tune the Step 2 SFT model on the top candidates from Step 4.
- **Weight each training example by its evaluator score** — higher-scoring simplifications contribute proportionally more to the gradient:
  ```python
  def weighted_loss(logits, labels, weights):
      ce_loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                labels.view(-1), reduction='none')
      ce_loss = ce_loss.view(labels.size()).mean(-1)
      return (ce_loss * weights).mean()
  ```
- The model is learning from its own best outputs, not average corpus pairs. This is where the 3–5 SARI point improvement occurs.
- **Expected outcome:** SARI ~43–47 on ASSET test.
- **Output:** `checkpoints/step5_distillation/`

### `step6_contrastive.py`
- **Purpose:** Step 6 — Contrastive Fine-Tuning with hard negatives.
- Can be combined with Step 5 in the same training pass or run immediately after.
- **Hard negatives (per training example, evaluator identifies weakest dimension):**
  - **Faithfulness-targeted:** Clause deletion (spaCy `advcl`/`relcl`), number substitution, negation removal.
  - **Readability-targeted:** Use the **source sentence itself** as the negative (no simplification = bad).
- **Contrastive loss:**
  ```python
  def contrastive_loss(good_logprob, bad_logprob, margin=0.5):
      return torch.clamp(margin - good_logprob + bad_logprob, min=0.0).mean()
  ```
- Weight contrastive loss at **0.2** relative to standard cross-entropy on good examples.
- **Output:** `checkpoints/step6_contrastive/` (or `step5_distillation/` if combined)

### `step7_human_feedback.py`
- **Purpose:** Step 7 — Human Feedback Calibration (recurring quality flywheel).
- **This step runs on a schedule**, not just once: every 2–3 weeks during development, quarterly once stable.
- **Process:**
  1. Load preference data from `data/human_feedback/`.
  2. Convert to DPO format → `data/evaluator/preference/dpo_pairs.jsonl`.
  3. Fine-tune the evaluator via DPO (calls `src/evaluator/calibrate.py`).
  4. Re-run Step 4 with updated evaluator (re-score cached candidates).
  5. Re-run Step 5 with updated top candidates.
- **Quality flywheel:** Evaluator improves → distillation signal improves → generator improves.

### `callbacks.py`
- **Purpose:** Custom training callbacks shared across steps.
- EASSE evaluation callback: SARI, BERTScore, FKGL on ASSET validation every N steps.
- Early stopping based on SARI (3 consecutive evaluations with no improvement).
- Checkpoint saving with best-model tracking.
- W&B or TensorBoard logging.

### `utils.py`
- **Purpose:** Shared training utilities.
- Data collation for seq2seq and causal LM formats.
- Weighted loss implementation.
- Gradient accumulation helpers.
- Mixed precision setup.
- Reproducibility (seed setting).

---

## Step Execution Order

```
Phase 0: Data pipeline (src/data_pipeline/)
Phase 1: Evaluator training (src/evaluator/train.py)

Step 1: step1_clean_data.py        (requires evaluator)
Step 2: step2_sft.py               (requires Step 1)
Step 3: step3_generate_candidates.py (requires Step 2)
Step 4: step4_score_candidates.py   (requires Steps 1, 3)
Step 5: step5_distillation.py       (requires Step 4)
Step 6: step6_contrastive.py        (requires Step 5)
Step 7: step7_human_feedback.py     (requires Step 6, Prolific data; re-runs Steps 4-5)
```

Entry points: `scripts/train_step{N}.py`
