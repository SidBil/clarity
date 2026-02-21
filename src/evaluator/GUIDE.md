# src/evaluator/ — Multi-Headed Evaluator Model (Section 3)

The evaluator is a single model with a shared encoder backbone and three specialized output heads. It is built **before any generator training** because it drives the entire training pipeline: it filters the initial corpus (Step 1), scores candidates during distillation (Step 4), identifies weak dimensions for contrastive negative generation (Step 6), and is periodically recalibrated on human feedback (Step 7).

**The evaluator never runs at inference time. It is a training tool only.**

---

## Files to Create

### `__init__.py`
- Export `MultiHeadedEvaluator`, `FaithfulnessHead`, `ReadabilityHead`, `FluencyHead`.

### `model.py`
- **Purpose:** Define the `MultiHeadedEvaluator` class.
- **Backbone:** `microsoft/deberta-v3-large` (disentangled attention, relative position encoding).
- **Input format:** `[CLS] source [SEP] simplified [SEP]`
- **Architecture:**
  ```python
  cls_output = deberta(**inputs).last_hidden_state[:, 0, :]  # CLS pooled, dim 1024

  # Head 1: Faithfulness
  # Linear(1024, 256) -> ReLU -> Linear(256, 1) -> Sigmoid → score in [0, 1]

  # Head 2: Readability
  # Linear(1024, 256) -> ReLU -> Linear(256, 1) → normalized FKGL delta

  # Head 3: Fluency
  # Linear(1024, 256) -> ReLU -> Linear(256, 2) -> Softmax → P(acceptable)
  ```
- **Scoring method:** `score(source, simplified)` returns:
  ```python
  {"faithfulness": float, "readability": float, "fluency": float, "combined": float}
  # combined = 0.5 * faithfulness + 0.3 * readability + 0.2 * fluency
  ```
- **Batch scoring:** `score_batch(sources, candidates)` for efficient candidate evaluation in Step 4.

### `heads.py`
- **Purpose:** Define the three scoring head architectures.

- **Head 1 — Faithfulness (weight: 0.5):**
  - Two-layer MLP → scalar in [0, 1].
  - Loss: Binary cross-entropy + contrastive loss (margin = 0.3).
  - **Initialization:** Pre-load weights from `facebook/bart-large-mnli` (NLI model on MultiNLI). Provides strong entailment prior that accelerates convergence. If Spearman < 0.65 after training, check this initialization was applied.

- **Head 2 — Readability (weight: 0.3):**
  - Two-layer MLP → regression scalar.
  - Target: Normalized delta FKGL: `max(0, min(1, (source_fkgl - simplified_fkgl) / 9.0))`.
  - Loss: MSE regression.
  - No human annotation — targets computed automatically via `textstat`.

- **Head 3 — Fluency (weight: 0.2):**
  - Two-layer MLP → 2-class softmax (acceptable/unacceptable).
  - Loss: Cross-entropy.
  - **Pool only over the simplified portion** of the concatenated input (CoLA labels single sentences).

### `losses.py`
- **Purpose:** Define joint training loss.
- **Joint loss:** `total = 0.5 * faithfulness_loss + 0.3 * readability_loss + 0.2 * fluency_loss`
- Faithfulness weight highest because it's the hardest constraint and most damaging when violated.
- Fluency gets lowest because modern LLMs rarely produce truly ungrammatical text.

### `train.py`
- **Purpose:** Evaluator training loop.
- **Training schedule:**
  1. **Epochs 1–2:** Freeze DeBERTa backbone. Train only the three heads. Prevents high-magnitude head gradients from corrupting pre-trained representations.
  2. **Epochs 3–5:** Unfreeze top 6 transformer layers. Train end-to-end with backbone LR **10x lower** than heads.
- **Validation:** Spearman correlation on held-out 200 manually annotated pairs. **Target: > 0.65 on faithfulness** before proceeding to generator training. If below 0.65, revise hard negatives or add more factuality-annotated pairs.

### `calibrate.py`
- **Purpose:** Recalibrate the evaluator on human preference data (Step 7).
- **Method:** DPO (Direct Preference Optimization) via TRL's `DPOTrainer`.
- **Config:**
  ```python
  DPOConfig(beta=0.1, max_length=512, max_prompt_length=256, learning_rate=5e-6)
  ```
- **Input:** `data/evaluator/preference/dpo_pairs.jsonl`
- **After calibration:** Re-score cached candidates, re-select top 2, re-run distillation. This is the quality flywheel.

---

## Why a Single Multi-Task Model

The joint model captures interactions between dimensions that three independent models would miss: a simplification that is faithful but barely changes anything will score poorly on readability, and the shared backbone learns to represent this trade-off. Three independent scorers would not penalize this failure mode.
