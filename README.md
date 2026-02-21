# Clarity — General-Purpose Text Simplification System

A production-grade text simplification pipeline that rewrites complex text into simpler language **without losing meaning**. Unlike summarization, Clarity preserves all original information while restructuring vocabulary and syntax for improved readability.

**Single-pass inference. All quality work happens during training.**

---

## Table of Contents

- [Overview](#overview)
- [Design Philosophy](#design-philosophy)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Training Pipeline](#training-pipeline)
- [Implementation Phases](#implementation-phases)
- [Datasets](#datasets)
- [Models](#models)
- [Evaluation](#evaluation)
- [Hardware Requirements](#hardware-requirements)
- [Library Dependencies](#library-dependencies)
- [Known Risks](#known-risks)

---

## Overview

Clarity handles two core subtasks within a single unified model:

- **Lexical simplification** — replacing complex words and multi-word expressions with simpler synonyms (e.g., "obfuscate" → "hide").
- **Syntactic simplification** — restructuring complex sentence constructions: splitting compound sentences, converting passive to active voice, reordering clauses for linearity.

The system simplifies news articles, scientific abstracts, government documents, product manuals, educational material, and any other text where complexity is a barrier to comprehension.

### What this system is NOT

- It does **not** summarize or compress text — every piece of information in the source must appear in the output.
- It does **not** translate between languages.
- It does **not** paraphrase arbitrarily (changing meaning while preserving surface form).
- It does **not** make subjective editorial decisions about content importance.

This is a hard constraint, not a soft preference, and it drives several architectural decisions including contrastive training with faithfulness-targeted negatives and rule-based entity/negation checks at inference time.

---

## Design Philosophy

### Why Training-Centric

**Inference-time complexity is a cost paid forever on every request. Training-time complexity is paid once.**

This architecture invests heavily in training — using a multi-headed evaluator, best-of-N distillation, and contrastive fine-tuning — so that the deployed model produces faithful, readable, fluent simplifications from **a single forward pass** with no iterative refinement loop or runtime evaluator.

An earlier version of this architecture included an iterative refinement loop at inference time (generate → evaluate → revise). This was discarded because it imposes latency on every request and adds infrastructure complexity that compounds in production. **Best-of-N distillation during training achieves the same or better quality by doing the search once rather than on every request.**

### How It Differs from Existing Systems

| System | Approach | Limitation |
|--------|----------|------------|
| Rewordify, Simplish | Surface-level word substitution | No faithfulness mechanism; regularly drops content |
| GPT-4 + basic prompt | Single LLM call | Fluent output but no mechanism to verify entailment |
| ACCESS, MUSS | SFT on parallel corpora | No explicit faithfulness supervision; no distillation |
| **Clarity** | SFT + best-of-N distillation + contrastive training + human feedback flywheel | Explicit faithfulness at 3 levels: evaluator, contrastive training, rule-based safety net |

---

## Architecture

The system consists of **8 sequential training steps** plus a thin rule-based safety net at inference time. Steps 1–7 are the training pipeline. Step 8 is inference-time only.

```
TRAINING PIPELINE (done once):

┌─────────────┐    ┌─────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ Multi-Headed │    │ SFT Baseline│    │ Generate 12     │    │ Score & Filter  │
│ Evaluator    │───▶│ (Flan-T5-XL │───▶│ Candidates per  │───▶│ Keep Top 2 per  │
│ (DeBERTa-v3) │    │  + QLoRA)   │    │ Source (vLLM)   │    │ Source          │
└─────────────┘    └─────────────┘    └─────────────────┘    └────────┬────────┘
       ▲                                                              │
       │           ┌─────────────┐    ┌─────────────────┐             │
       │           │ Contrastive │◀───│ Best-of-N       │◀────────────┘
       │           │ Fine-Tuning │    │ Distillation    │
       │           └──────┬──────┘    └─────────────────┘
       │                  │
       │           ┌──────▼──────┐
       └───────────│ Human       │  (recurring quality flywheel)
                   │ Feedback    │
                   └─────────────┘

INFERENCE (every request):

  Input ──▶ Single Forward Pass ──▶ Rule-Based Safety Net ──▶ Output
            (trained model)         (negation, entities,
                                     conditionals)
```

### Core Components

1. **Multi-Headed Evaluator** (training-time only) — DeBERTa-v3-large with three scoring heads (faithfulness 0.5, readability 0.3, fluency 0.2). Built *before* any generator training. Drives the entire pipeline: filters the initial corpus, scores candidates during distillation, and is recalibrated on human feedback. **Never runs at inference time.**

2. **Generator** — Flan-T5-XL (3B) or LLaMA 3.1 8B, fine-tuned via QLoRA. Trained through SFT → distillation → contrastive fine-tuning. Produces simplified text in a single forward pass.

3. **Best-of-N Distillation** — The model generates 12 candidates per training source at varied temperatures. The evaluator scores all candidates and keeps the top 2. The model is then re-trained on these high-quality self-generated outputs, weighted by evaluator score. This is where the major quality jump over baseline SFT occurs.

4. **Contrastive Fine-Tuning** — Trains the model on hard negatives targeting specific failure modes: clause deletion (faithfulness), number substitution, negation removal, and using the source itself as a readability negative.

5. **Rule-Based Safety Net** (inference-time only) — A thin deterministic layer that catches the small fraction of outputs (<5%) where the model drops a negation, entity, number, or conditional. Triggers exactly one re-generation with an explicit prompt when fired.

6. **Human Feedback Flywheel** — Periodic collection of 500 preference pairs on Prolific → fine-tune evaluator via DPO → re-run distillation with improved scoring → generator improves. This is the quality flywheel.

---

## Project Structure

```
clarity/
├── README.md                        # This file
├── requirements.txt                 # Python dependencies with pinned versions
├── .gitignore
│
├── configs/                         # Training, evaluation, and deployment configs
│   └── GUIDE.md
│
├── data/                            # All data artifacts (not committed to git)
│   ├── raw/                         # Downloaded corpora before processing
│   │   └── GUIDE.md
│   ├── processed/                   # Filtered, aligned, split training data
│   │   └── GUIDE.md
│   ├── synthetic/                   # LLM-generated simplification pairs
│   │   └── GUIDE.md
│   ├── evaluator/                   # Evaluator-specific training data
│   │   └── GUIDE.md
│   ├── candidates/                  # Best-of-N candidate outputs (Step 3-4)
│   │   └── GUIDE.md
│   └── human_feedback/              # Preference data from Prolific
│       └── GUIDE.md
│
├── src/                             # Core source code
│   ├── data_pipeline/               # Data loading, filtering, mixing (Phase 0)
│   │   └── GUIDE.md
│   ├── generator/                   # Generator model and prompts (Section 4)
│   │   └── GUIDE.md
│   ├── evaluator/                   # Multi-headed evaluator (Section 3)
│   │   └── GUIDE.md
│   ├── training/                    # 8-step training pipeline (Section 5)
│   │   └── GUIDE.md
│   ├── postprocessing/              # Rule-based safety net (Section 6.2)
│   │   └── GUIDE.md
│   ├── document_processing/         # Document-level simplification (Section 7)
│   │   └── GUIDE.md
│   └── inference/                   # Single-pass inference serving (Section 6.1)
│       └── GUIDE.md
│
├── evaluation/                      # Evaluation scripts and protocols (Section 8)
│   └── GUIDE.md
│
├── scripts/                         # Top-level entry-point scripts
│   └── GUIDE.md
│
├── checkpoints/                     # Saved model weights (not committed to git)
│
├── notebooks/                       # Exploratory Jupyter notebooks
│
└── deployment/                      # Deployment and infrastructure configs
    └── GUIDE.md
```

> Each directory contains a `GUIDE.md` explaining what files belong there, their purpose, and implementation details.

---

## Training Pipeline

The pipeline has **8 sequential steps**. Steps 1–7 are training. Step 8 is inference-time only.

| Step | Name | What Happens |
|------|------|-------------|
| **1** | Clean Data | Apply compression ratio, entailment, and length filters to all corpora. Discard bottom 30% by evaluator score. |
| **2** | Supervised Fine-Tuning | Train base model on filtered corpus with QLoRA. Produces baseline (SARI ~38–42). |
| **3** | Generate Candidates | Run baseline on every training source 12 times at temperatures 0.3–0.9 using vLLM. ~6M candidates total. |
| **4** | Score & Filter | Run all candidates through evaluator. Keep top 2 per source by combined score. |
| **5** | Best-of-N Distillation | Re-train the model on top candidates, weighted by evaluator score. Major quality jump (SARI ~43–47). |
| **6** | Contrastive Fine-Tuning | Add hard negatives (clause deletion, number swap, negation removal, source-as-negative). |
| **7** | Human Feedback | Collect 500 preference pairs on Prolific. Fine-tune evaluator via DPO. Re-run Steps 4–5. Quality flywheel. |
| **8** | Inference | Single forward pass + rule-based safety net. No evaluator at runtime. |

---

## Implementation Phases

| Phase | Duration | Deliverable | Key Metric | Critical Dependencies |
|-------|----------|-------------|------------|----------------------|
| **0: Data Pipeline** | 2–3 weeks | Filtered parallel corpus; EASSE running | Corpus ready | Newsela access request (start immediately) |
| **1: Evaluator** | 2–3 weeks | DeBERTa evaluator trained | Spearman > 0.65 on held-out | arXiv:2204.07562 factuality data; CoLA |
| **2: SFT Baseline** | 2–3 weeks | Fine-tuned Flan-T5-XL | SARI > 38 on ASSET | Phase 0 complete; 1x A100 |
| **3: Candidate Gen** | 3–5 days compute | 12M candidates cached to disk | All generated | Phase 2 complete; vLLM |
| **4: Distillation** | 1–2 weeks | Distilled model | SARI > 43 on ASSET | Phases 1 and 3 complete |
| **5: Contrastive** | 1–2 weeks | Final generator | Reduced faithfulness errors | Phase 4 complete; spaCy |
| **6: Human Feedback** | 2–3 weeks | Updated evaluator + second distillation | Krippendorff alpha > 0.55 | Prolific account; Phase 5 |
| **7: Rule Layer + Serving** | 1–2 weeks | Production system with monitoring | Fallback rate < 5% | Phase 5 or 6 complete |

**Total: ~14–18 weeks** for 2–3 ML engineers.

**Critical path:** Request Newsela access on day one. Prototype Phase 2 with WikiLarge + OneStopEnglish while access is pending.

---

## Datasets

### Primary Parallel Corpora (Generator Training)

| Dataset | Size | Source | Access |
|---------|------|--------|--------|
| **WikiLarge** | ~296K sentence pairs | English Wikipedia ↔ Simple English Wikipedia | `load_dataset('wiki_auto', 'auto_acl')` |
| **Newsela** | ~550K sentence pairs | 1,130 news articles at 4 reading levels | Request at newsela.com/research |
| **OneStopEnglish** | ~36K sentence pairs | Guardian articles at 3 reading levels | `load_dataset('onestopqa', 'all')` |
| **Cochrane-auto** | ~4K paired sections | Biomedical systematic reviews | `load_dataset('gracinet/cochrane-auto')` |
| **ASSET** | 2,350 × 10 refs | Crowdsourced multi-operation simplifications | `load_dataset('asset')` — **evaluation only** |
| **TurkCorpus** | 2,350 × 8 refs | Crowdsourced word-level simplifications | `load_dataset('turk')` — **evaluation only** |

### Initial Data Filtering (Applied Before Any Training)

All corpora pass through three automatic filters:
1. **Compression ratio:** Keep only 60–95% of source token length.
2. **Entailment:** Run through `facebook/bart-large-mnli`; discard pairs with entailment probability < 0.65.
3. **Length:** Discard source < 8 tokens or > 150 tokens.

Expected retention: ~70% WikiLarge, ~85% Newsela, ~90% OneStopEnglish.

### Synthetic Data

For domains without parallel corpora (government regulations, technical manuals, scientific abstracts):
- Generate 3 candidates per source at temperatures 0.3, 0.5, 0.7.
- **Filter by entailment score** (bart-large-mnli, threshold 0.75).
- Human-review 10%; revise prompt if error rate > 15%.

### Evaluator Training Data

| Head | Data Source | Purpose |
|------|------------|---------|
| **Faithfulness** | Factuality annotations (arXiv:2204.07562) + auto-generated negatives | Faithful vs. unfaithful classification |
| **Readability** | FKGL deltas computed over all training pairs | Readability improvement regression |
| **Fluency** | CoLA (10,657 sentences) + BEA-2019 GEC data | Grammatical acceptability |

### Human Feedback Data

- 500 preference pairs per round via **Prolific** (not MTurk).
- Annotators rate faithfulness, readability, fluency on 1–5 Likert scales.
- Used to fine-tune the **evaluator** via DPO (not the generator directly).
- Every 2–3 weeks during development, quarterly once stable.

---

## Models

### Generator Options

| Model | Parameters | License | Context | Best For |
|-------|-----------|---------|---------|----------|
| **Flan-T5-XL** | 3B | Apache 2.0 | 512 tokens | Recommended starting point. Best compute efficiency. |
| **Flan-T5-XXL** | 11B | Apache 2.0 | 512 tokens | Higher quality, 2x GPU memory. |
| **Mistral 7B Instruct v0.3** | 7B | Apache 2.0 | 32K tokens | Handles longer documents natively. |
| **LLaMA 3.1 8B Instruct** | 8B | Meta Community | 128K tokens | Best instruction-following, strongest world knowledge. |

### Evaluator

- **DeBERTa-v3-large** (`microsoft/deberta-v3-large`) — disentangled attention encoder.
- Faithfulness head initialized from `facebook/bart-large-mnli` NLI weights.
- **Training-time tool only.** Never runs during inference.
- Periodically recalibrated on human feedback via DPO.

### Fine-Tuning: QLoRA

4-bit quantized base + LoRA adapters targeting `q_proj`, `v_proj`, `k_proj`, `out_proj`.
- Rank: 16, Alpha: 32, Dropout: 0.05
- Enables fine-tuning a 7B model on a single A100 40GB.

---

## Evaluation

### Automated Metrics (via EASSE)

| Metric | What It Measures | Target |
|--------|-----------------|--------|
| **SARI** | Quality of additions, deletions, kept n-grams | > 44 on ASSET |
| **BERTScore F1** | Semantic similarity via contextual embeddings | > 0.88 on ASSET |
| **FKGL Delta** | Grade-level readability reduction | > 1.5 grade levels |
| **SAMSA** | Sentence splitting quality specifically | > 0.60 |

### Human Evaluation (via Prolific)

- 200 source texts, 3 annotators each (600 annotations).
- 4 dimensions: Faithfulness, Simplicity, Fluency, Coherence (1–5 Likert).
- Gold-standard QC items; exclude annotators failing > 1.
- Target: Krippendorff's alpha ≥ 0.55 on faithfulness.

### Comprehension Testing

- 60 participants, original vs. simplified, 10 documents each.
- Target: ≥ 15% higher comprehension accuracy on technical passages.

---

## Hardware Requirements

| Task | Minimum | Recommended | Cloud Cost |
|------|---------|-------------|------------|
| Evaluator training | 1x A100 40GB | 1x A100 80GB | $3–6/hr |
| SFT (Step 2) | 1x A100 40GB | 2x A100 80GB | $6–12/hr |
| Candidate generation (Step 3) | 1x A100 40GB | 2x A100 40GB | $6–12/hr for ~35 hrs |
| Distillation + contrastive (Steps 5–6) | 1x A100 40GB | 2x A100 40GB | $6–12/hr |
| **Inference (production)** | **1x T4 16GB** | **1x A10G 24GB** | **$0.75–2/hr** |

---

## Library Dependencies

| Library | Version | Purpose |
|---------|---------|---------|
| `transformers` | ≥ 4.44 | Model loading, training, generation |
| `peft` | ≥ 0.12 | LoRA / QLoRA fine-tuning |
| `trl` | ≥ 0.10 | DPO trainer for evaluator calibration |
| `accelerate` | ≥ 0.33 | Multi-GPU training, mixed precision |
| `bitsandbytes` | ≥ 0.43 | 4/8-bit quantization for QLoRA |
| `datasets` | ≥ 2.21 | Hugging Face dataset loading |
| `easse` | latest | SARI, FKGL, BLEU, SAMSA evaluation |
| `bert_score` | ≥ 0.3.13 | BERTScore with roberta-large |
| `spacy` | ≥ 3.7 | Dependency parsing, NER, coreference |
| `coreferee` | latest | Coreference resolution for document-level |
| `textstat` | ≥ 0.7 | FKGL, Gunning Fog, Dale-Chall |
| `vllm` | ≥ 0.5 | Fast inference serving (PagedAttention) + candidate generation |
| `sentence-transformers` | ≥ 3.0 | Sentence embeddings for contrastive learning |

---

## Known Risks

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| SARI doesn't capture structural simplification quality | High | Medium | Always run human eval alongside SARI; use SAMSA for splitting |
| Evaluator Spearman < 0.65 after training | Medium | High | Revise hard negatives; add more factuality data; verify bart-large-mnli init |
| Candidate generation produces near-duplicates at low temperature | Medium | Medium | Widen temperature range to 0.3–1.0; add diversity penalty (repetition_penalty=1.1) |
| Newsela access delayed or denied | Low–Medium | High | Start with WikiLarge + OneStopEnglish + synthetic pairs (SARI > 36 viable) |
| Rule-based fallback > 15% on new domain | High (new domains) | Medium | Collect ≥ 1,000 synthetic pairs per new domain before deploying |
| Flan-T5 truncation on inputs > 512 tokens | High (long docs) | Medium | Sliding window chunking at sentence boundaries under 400 tokens |
| Human annotator agreement < 0.55 on faithfulness | Low | High | Revise annotation guidelines; add QC items; restrict to high-agreement annotators |

---

## First Milestone Target

> **SARI > 43** on ASSET test set, **zero entity errors** on a 50-sentence technical domain test set, and **human faithfulness score > 4.0/5.0** on a 100-sentence Prolific evaluation. Achievable in approximately **10 weeks** with two engineers.
