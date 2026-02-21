# src/data_pipeline/ — Data Loading, Filtering, and Mixing (Phase 0)

This module handles all data acquisition, cleaning, alignment, and filtering. It transforms raw corpora from `data/raw/` into training-ready splits in `data/processed/`. This is the first code written in the project (Phase 0, weeks 1–3).

---

## Files to Create

### `__init__.py`
- Standard package init. Export key functions.

### `download.py`
- **Purpose:** Download all publicly available datasets from Hugging Face and other sources.
- **Responsibilities:**
  - Download WikiLarge via `load_dataset('wiki_auto', 'auto_acl')`
  - Download ASSET via `load_dataset('asset')`
  - Download TurkCorpus via `load_dataset('turk')`
  - Download OneStopEnglish via `load_dataset('onestopqa', 'all')`
  - Download Cochrane-auto via `load_dataset('gracinet/cochrane-auto')`
  - Download CoLA via `load_dataset('glue', 'cola')`
  - Save each to `data/raw/{dataset_name}/`
  - Print instructions for manually-required datasets (Newsela, CLEF, factuality annotations)

### `align.py`
- **Purpose:** Sentence-level alignment for corpora that provide document-level parallel text.
- **Newsela alignment:** Apply Wiki-Auto alignment algorithm (Jiang et al., 2020) to adjacent version pairs only (0→1, 1→2, 2→3, 3→4).
- **OneStopEnglish alignment:** Align across three reading levels.
- **External dependency:** [github.com/chaojiang06/wiki-auto](https://github.com/chaojiang06/wiki-auto)

### `filter.py`
- **Purpose:** Apply the three-stage quality filter to all parallel corpora.
- **Three filters (applied to every corpus):**
  1. **Compression ratio filter:** Keep only pairs where simplified is 60–95% of source token length. Also discard pairs with normalized edit distance < 0.05 (near-duplicates).
  2. **Entailment filter:** Run source and simplified through `facebook/bart-large-mnli`. Discard pairs with entailment probability < 0.65.
  3. **Length filter:** Discard source < 8 tokens or > 150 tokens.
- **Expected retention:** ~70% WikiLarge, ~85% Newsela, ~90% OneStopEnglish.
- **Dependencies:** `transformers` (for bart-large-mnli), `spacy` or tokenizer for token counting

### `evaluator_filter.py`
- **Purpose:** Additional evaluator-based filtering (Step 1 of the training pipeline).
- **Runs after the evaluator is trained** (Phase 1).
- Score all remaining corpus pairs with the multi-headed evaluator.
- Discard the bottom 30% by combined evaluator score.
- Output: the Phase 1 training set (~450,000–500,000 pairs).

### `compute_readability.py`
- **Purpose:** Compute readability metrics for every source–simplified pair.
- **Metrics:**
  - Flesch-Kincaid Grade Level (FKGL) via `textstat.flesch_kincaid_grade()`
  - Gunning Fog Index via `textstat.gunning_fog()`
  - Dale-Chall Readability Score
  - **Normalized delta FKGL:** `max(0, min(1, delta / max_delta))` where `max_delta ≈ 9.0`
- **Output:** `data/processed/readability_scores.jsonl` and `data/evaluator/readability/readability_regression.jsonl`

### `mix.py`
- **Purpose:** Combine all filtered corpora into final training splits.
- **Responsibilities:**
  - Concatenate filtered corpora
  - Shuffle deterministically (fixed random seed)
  - Split into train/val/test
  - Compute and write `corpus_stats.json`

### `generate_fidelity_negatives.py`
- **Purpose:** Generate hard negatives for the evaluator's faithfulness head.
- **Methods:**
  1. **Clause deletion:** spaCy dependency parser to find `advcl`/`relcl` spans, remove them.
  2. **Number substitution:** Find number tokens, replace with different plausible numbers.
  3. **Negation removal:** Find `dep_` tag `"neg"` tokens, remove them.
- **Output:** `data/evaluator/fidelity/unfaithful_pairs.jsonl` and `contrastive_triplets.jsonl`

### `prepare_evaluator_data.py`
- **Purpose:** Orchestrate all evaluator data preparation.
- Prepare faithful pairs from ASSET references.
- Call `generate_fidelity_negatives.py` for hard negatives.
- Call `compute_readability.py` for readability regression targets.
- Process CoLA and BEA-2019 for fluency head.

### `synthetic_generator.py`
- **Purpose:** Generate synthetic simplification pairs using GPT-4 or Claude.
- **Filtering:** Score each generation with `facebook/bart-large-mnli`. **Discard candidates with entailment probability < 0.75** (stricter than corpus filtering).
- Human-review 10%; revise prompt if error rate > 15%.

---

## Execution Order

```
download.py → align.py → filter.py → compute_readability.py → mix.py
                                    ↘ generate_fidelity_negatives.py → prepare_evaluator_data.py

After evaluator training (Phase 1):
evaluator_filter.py  (discards bottom 30% by evaluator score)
```
