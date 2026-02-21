# src/document_processing/ — Document-Level Simplification (Section 7)

This module extends the sentence-level pipeline to handle multi-paragraph documents while maintaining cross-sentence coherence. It adds two capabilities on top of the sentence-level pipeline: sliding window context and coreference resolution.

---

## Files to Create

### `__init__.py`
- Export `simplify_document()`.

### `document_simplifier.py`
- **Purpose:** The main document-level simplification pipeline.
- **Approach: Sliding Window Context**
  - When simplifying sentence N, include the simplified versions of sentences N-2 and N-1 in the generator's context window.
  - This prevents the most common coherence failures: pronoun reference ambiguity and topic drift.
  - Costs nothing in architecture changes.
- **Implementation:**
  ```python
  def simplify_document(sentences):
      simplified = []
      for i, sentence in enumerate(sentences):
          context = simplified[max(0, i-2):i]
          prompt = build_prompt(sentence, context=context)
          output = simplify(prompt)  # single-pass + rule checks
          simplified.append(output)
      return simplified
  ```
- **Each sentence** goes through the full single-pass pipeline: generator forward pass → rule-based safety net.

### `coreference.py`
- **Purpose:** Resolve coreferences before simplification to prevent pronoun ambiguity after sentence splitting.
- **Problem:** When the model splits a long sentence into two, the second sentence sometimes begins with a pronoun (he, she, it, they) without a clear antecedent.
- **Solution:** Resolve pronouns in the source **before** simplification, substituting pronoun references with the noun phrase they refer to. This prevents ambiguity without requiring any additional model at inference time.
- **Implementation:**
  ```python
  import spacy
  import coreferee

  nlp = spacy.load('en_core_web_sm')
  nlp.add_pipe('coreferee')

  def resolve_coreferences(text):
      doc = nlp(text)
      resolved = doc._.coref_resolved
      return resolved
  ```
- **Dependencies:** `coreferee` (`pip install coreferee && python -m coreferee install en`)

### `chunking.py`
- **Purpose:** Handle documents that exceed model context limits.
- Split input documents at sentence boundaries when input exceeds 400 tokens (Flan-T5) or model-appropriate limits.
- Ensure chunks overlap by 1–2 sentences for context continuity.
- Reassemble simplified chunks, deduplicating overlapping sentences.

### `sentence_segmenter.py`
- **Purpose:** Robust sentence segmentation for input documents.
- Use spaCy's sentence segmentation (`doc.sents`).
- Handle edge cases: bulleted lists, numbered items, headers.
- Preserve paragraph boundaries for reassembly.

---

## Pipeline Flow for Documents

```
Input Document
    │
    ▼
Sentence Segmentation (sentence_segmenter.py)
    │
    ▼
Coreference Resolution (coreference.py)  ← resolves pronouns in source
    │
    ▼
For each sentence (with sliding window context):
    │
    ├── Single Forward Pass (generator)
    ├── Rule-Based Safety Net (postprocessing)
    │
    ▼
Reassembled Simplified Document
```
