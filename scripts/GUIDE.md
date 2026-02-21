# scripts/ — Top-Level Entry-Point Scripts

Main entry-point scripts that orchestrate the pipeline. Each script composes modules from `src/` with configuration from `configs/`.

---

## Files to Create

### Phase 0: Data Pipeline

#### `download_data.py`
- Download all publicly available datasets.
- Usage: `python scripts/download_data.py --output-dir data/raw/`

#### `prepare_data.py`
- Full data processing: align → filter (compression, entailment, length) → compute readability → mix.
- Usage: `python scripts/prepare_data.py --config configs/data/data_pipeline.yaml`

#### `generate_synthetic.py`
- Generate synthetic pairs for new domains.
- Usage: `python scripts/generate_synthetic.py --source-dir data/synthetic/source_documents/`

### Phase 1: Evaluator

#### `train_evaluator.py`
- Train the multi-headed evaluator. **Must complete before any generator training.**
- Usage: `python scripts/train_evaluator.py --config configs/model/evaluator.yaml`
- Output: `checkpoints/evaluator/`
- **Validate:** Spearman > 0.65 on faithfulness.

### Steps 1–7: Generator Training Pipeline

#### `train_step1_clean.py`
- Score all corpus pairs with evaluator, discard bottom 30%.
- Usage: `python scripts/train_step1_clean.py --evaluator-checkpoint checkpoints/evaluator/`

#### `train_step2_sft.py`
- Supervised fine-tuning on cleaned data.
- Usage: `python scripts/train_step2_sft.py --config configs/training/step2_sft.yaml`
- Output: `checkpoints/step2_sft/`

#### `train_step3_candidates.py`
- Generate 12 candidates per training source via vLLM.
- Usage: `python scripts/train_step3_candidates.py --checkpoint checkpoints/step2_sft/ --config configs/training/step3_candidates.yaml`
- Output: `data/candidates/raw_candidates.jsonl`
- **~30–40 hours compute on A100.**

#### `train_step4_score.py`
- Score all candidates with evaluator, keep top 2 per source.
- Usage: `python scripts/train_step4_score.py --evaluator checkpoints/evaluator/ --candidates data/candidates/raw_candidates.jsonl`
- Output: `data/candidates/top_candidates.jsonl`

#### `train_step5_distillation.py`
- Best-of-N distillation: train on top candidates weighted by evaluator score.
- Usage: `python scripts/train_step5_distillation.py --config configs/training/step5_distillation.yaml`
- Output: `checkpoints/step5_distillation/`

#### `train_step6_contrastive.py`
- Contrastive fine-tuning with hard negatives.
- Usage: `python scripts/train_step6_contrastive.py --config configs/training/step6_contrastive.yaml`
- Output: `checkpoints/step6_contrastive/`

#### `train_step7_feedback.py`
- Human feedback calibration: update evaluator via DPO, re-run distillation.
- Usage: `python scripts/train_step7_feedback.py --config configs/training/step7_human_feedback.yaml`
- **Recurring:** every 2–3 weeks during development, quarterly once stable.

### Evaluation

#### `evaluate.py`
- Run automated evaluation on a test set.
- Usage: `python scripts/evaluate.py --checkpoint checkpoints/step6_contrastive/ --test-set asset`

#### `run_human_eval.py`
- Prepare materials and analyze results for Prolific human evaluation.
- Usage: `python scripts/run_human_eval.py --phase prepare|analyze`

### Deployment

#### `run_inference.py`
- Start the production inference server.
- Usage: `python scripts/run_inference.py --config configs/deployment/inference.yaml --checkpoint checkpoints/final-model/`

#### `batch_simplify.py`
- Batch simplification for offline document processing.
- Usage: `python scripts/batch_simplify.py --input documents.jsonl --output simplified.jsonl`

---

## Full Execution Order

```
 1. download_data.py
 2. prepare_data.py
 3. generate_synthetic.py        (optional, for new domains)
 4. train_evaluator.py           (Phase 1 — must complete before Steps 1-7)
 5. train_step1_clean.py
 6. train_step2_sft.py
 7. evaluate.py                  (benchmark SFT baseline)
 8. train_step3_candidates.py    (~30-40 hrs)
 9. train_step4_score.py
10. train_step5_distillation.py
11. train_step6_contrastive.py
12. evaluate.py                  (benchmark final model)
13. train_step7_feedback.py      (after Prolific data collected)
14. evaluate.py                  (benchmark after feedback loop)
15. run_human_eval.py --phase prepare
16. run_human_eval.py --phase analyze
17. run_inference.py             (deploy)
```
