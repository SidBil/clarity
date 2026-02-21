# src/postprocessing/ — Rule-Based Safety Net (Section 6.2)

This module implements the thin deterministic safety layer that runs **after** the single forward pass at inference time. It catches the small fraction of outputs where the model drops a critical structural element, and triggers **exactly one re-generation** with a more explicit prompt when it fires. It does not loop.

**This layer fires on under 5% of requests** for general text and up to 15% for highly technical or conditional-heavy text. It is the only quality check at inference time — the evaluator is never used during inference.

---

## Files to Create

### `__init__.py`
- Export the main `rule_based_check()` function.

### `pipeline.py`
- **Purpose:** Orchestrate all checks in sequence.
- **Responsibilities:**
  - Accept `(source, simplified)` pair.
  - Run checks in order: negation → entities/numbers → conditionals.
  - If any check fails, trigger **exactly one re-generation** with a specialized prompt. No looping.
  - Return the final output with metadata indicating which checks fired.
  - **Interface:**
    ```python
    def rule_based_check(source, simplified, llm, params):
        simplified = check_negation(source, simplified, llm, params)
        simplified = check_entities_and_numbers(source, simplified, llm, params)
        simplified = check_conditionals(source, simplified, llm, params)
        return simplified
    ```

### `negation.py`
- **Purpose:** Detect dropped negations.
- **Problem:** "The drug did not reduce blood pressure" → "The drug affected blood pressure." Catastrophic in many domains.
- **Implementation:**
  ```python
  def check_negation(source, simplified, llm, params):
      source_has_neg = any(t.dep_ == 'neg' for t in nlp(source))
      output_has_neg = any(t.dep_ == 'neg' for t in nlp(simplified))
      if source_has_neg and not output_has_neg:
          prompt = build_negation_prompt(source)
          return llm.generate([prompt], params)[0].outputs[0].text
      return simplified
  ```

### `entities.py`
- **Purpose:** Verify all numbers, percentages, dates, named entities appear verbatim.
- **Implementation:**
  - Extract named entities with spaCy NER.
  - Separately extract numbers with regex: `r'\b\d+[\.,]?\d*%?\b'`
  - If any are missing, re-generate with a prompt listing the missing items.

### `conditionals.py`
- **Purpose:** Preserve conditional and causal structures.
- **Triggers:** "if," "unless," "provided that," "as long as," "on condition that," "in the event that"
- **Implementation:** Lexical check on source and simplified — if source contains a conditional trigger and simplified does not, re-generate.
- **Note:** This is a lexical check, not dependency-based. Simpler and sufficient for the safety net.

### `utils.py`
- **Purpose:** Shared utilities.
- spaCy model loading (load once, reuse).
- Regex patterns.
- Re-generation prompt builders.

---

## Key Design Decisions

1. **No evaluator at inference time.** All quality comes from training (distillation + contrastive fine-tuning).
2. **No looping.** Each check triggers at most one re-generation. This bounds worst-case latency.
3. **The safety net is cheap.** spaCy dependency parsing and regex matching add negligible latency (<10ms).
4. **Monitoring:** Track the fraction of outputs triggering each check. Alert if any exceeds 15% (possible domain shift or model degradation).
