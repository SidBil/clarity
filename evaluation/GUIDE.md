# evaluation/ — Evaluation Scripts and Protocols (Section 8)

Evaluation is where simplification projects most commonly under-invest. Automated metrics give an incomplete picture. Both automated and human evaluation are required.

---

## Files to Create

### `automated_metrics.py`
- **Purpose:** Compute all automated evaluation metrics using the EASSE toolkit.
- **Always evaluate against the ASSET test set** (359 sentences, 10 references each) — the community standard benchmark.
- **CLI usage:**
  ```bash
  pip install easse
  easse evaluate -t asset_test -m 'bleu,sari,fkgl' --sys_sents_path your_outputs.txt
  ```
- **Metrics and targets:**

  | Metric | What It Measures | Target | Notes |
  |--------|-----------------|--------|-------|
  | **SARI** | Quality of additions, deletions, kept n-grams | **> 44** | Primary metric. Use EASSE implementation (original has overflow bug). |
  | **BERTScore F1** | Semantic similarity via contextual embeddings | **> 0.88** | More robust to paraphrasing than BLEU. Use `roberta-large` backbone. |
  | **FKGL Delta** | Mean grade-level reduction | **> 1.5 grades** | Compute via `textstat`. |
  | **SAMSA** | Sentence splitting quality specifically | **> 0.60** | Also in EASSE. Use when model performs substantial splitting. |

- **Dependencies:** `easse`, `bert_score`, `textstat`

### `human_eval_protocol.md`
- **Purpose:** Specification for running human evaluation on Prolific.
- **Contents:**
  - Sample: 200 source texts, 3 annotators each = 600 annotations.
  - 4 dimensions rated on 1–5 Likert scales:

    | Dimension | Question | What It Measures |
    |-----------|----------|-----------------|
    | Faithfulness | Does the simplified text preserve all information? | Content deletion, hallucination |
    | Simplicity | Is the simplified text easier to read? | Readability gain |
    | Fluency | Is the text grammatically correct and natural? | Grammatical acceptability |
    | Coherence | Does the text flow naturally as a whole? | Discourse-level quality |

  - **QC:** 2 gold-standard items per annotator with unambiguous correct answers. Exclude annotators failing > 1.
  - **Agreement:** Krippendorff's alpha ≥ 0.55 on faithfulness before reporting.
  - **Annotators:** Fluent English speakers, 25–60, via Prolific. ≥ $15/hour.

### `human_eval_analysis.py`
- **Purpose:** Analyze human evaluation results.
- Compute per-dimension mean scores and confidence intervals.
- Compute Krippendorff's alpha.
- Filter out failed QC annotators.
- Generate comparison tables and visualizations.

### `comprehension_test.py`
- **Purpose:** Comprehension testing — the gold standard validation. Run once before deployment.
- **Protocol:**
  - 60 participants on Prolific (native English speakers, no specialist knowledge).
  - Each reads original or simplified version of 10 documents.
  - 3–5 multiple-choice comprehension questions per document.
  - Compare groups using **Wilcoxon signed-rank test**.
  - Target: ≥ 15% higher accuracy on technical passages.

### `comprehension_questions/`
- **Purpose:** Comprehension test materials.
- `documents.jsonl` — 10 test documents.
- `questions.jsonl` — 3–5 multiple-choice questions per document.

### `generate_outputs.py`
- **Purpose:** Generate system outputs on evaluation test sets.
- Load model, run single-pass inference + rule-based checks on ASSET test set.
- Save in EASSE format (one sentence per line).

### `compare_baselines.py`
- **Purpose:** Compare against published baselines.
- **Approximate SARI scores on ASSET:**
  - Identity (copy source): ~26
  - Simple rule-based: ~33
  - ACCESS (controllable): ~40
  - MUSS: ~42
  - Top LLM-based: ~47
  - **Clarity target: > 44**

---

## What SARI Does NOT Capture

SARI correlates poorly with human judgments on structurally complex simplifications (Sulem et al., 2018). A model doing mostly word substitutions will outscore one doing deeper restructuring on SARI. **This is why human evaluation is not optional.**
