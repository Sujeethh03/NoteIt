# EVAL.md

The eval is what turns this from "another RAG demo" into a portfolio piece a Sarvam / Krutrim / Razorpay recruiter will actually read.

Without numbers: "I built a RAG note app."
With numbers: "I improved recall@10 from 0.62 → 0.84 by adding a cross-encoder reranker over hybrid retrieval, at p95 latency of 340ms and $0.18 per 1k queries."

Guess which one gets the callback.

---

## Dataset construction

### Notes corpus (300–500 notes)
- Mix of realistic note types: meetings, ideas, todos, journals, references.
- Real notes if possible (yours, sanitized). Otherwise synthetic — generate with an LLM, then **hand-edit** for realism. Pure LLM-generated corpora are too clean and inflate metrics.
- Save to `eval/data/notes.jsonl`. One JSON object per line:
  ```json
  {"note_id": "n_0001", "title": "...", "content": "...", "created_at": "...", "type": "meeting"}
  ```

### Query set (100 queries, 20 per category)

| Category | Purpose | Example |
|---|---|---|
| **Exact-term** | BM25 should win alone | "AWS cost review Q2" |
| **Paraphrase** | Dense should win alone | "cloud spending analysis" (relevant note says "AWS bill breakdown") |
| **Multi-hop** | Requires combining information | "the thing Ramesh mentioned about latency last quarter" |
| **Ambiguous** | Multiple plausible candidates, tests reranker | "the pricing idea" |
| **Negative** | Should return "no relevant notes" | "how do I fix a diesel engine" (nothing related in corpus) |

### Labels (qrels)
For each query, label the set of relevant note_ids. Typically 1–5 per query. For negatives, empty list.

Save to `eval/data/qrels.jsonl`:
```json
{"query_id": "q_0001", "query": "...", "category": "paraphrase", "relevant_note_ids": ["n_0042", "n_0087"]}
```

### Honesty rules for labeling
- Label **before** you build the retriever, not after. Otherwise you unconsciously label whatever the retriever finds.
- Have someone else (or an LLM as a sanity check) review a sample of labels.
- Don't relabel to make numbers look better. Document any relabeling in a `LABELS_CHANGELOG.md`.

---

## Metrics

| Metric | What it measures | Target |
|---|---|---|
| Recall@5 | Did the top 5 include a relevant note? | > 0.80 |
| Recall@10 | Did the top 10 include a relevant note? | > 0.90 |
| MRR | How high did the first relevant note rank? | > 0.65 |
| p95 latency (end-to-end) | Tail retrieval time | < 500ms |
| Cost per 1k queries | Embeddings + rerank + LLM | Track it |
| Refusal accuracy | On negative queries, did the confidence gate correctly refuse? | > 0.85 |

- Report **p95 latency**, not average. Averages hide the tail.
- Cost includes embedding cost (yours or API), not just LLM cost.

---

## Ablation table (the README hero)

Fill this in with your real numbers when Phase 3 runs complete:

| Configuration | Recall@5 | Recall@10 | MRR | p95 (ms) | $/1k | Refusal acc. |
|---|---|---|---|---|---|---|
| BM25 only |  |  |  |  |  |  |
| Dense only (bge-small) |  |  |  |  |  |  |
| Hybrid (RRF) |  |  |  |  |  |  |
| Hybrid + reranker |  |  |  |  |  |  |

The delta between "Dense only" and "Hybrid + reranker" is the story. That's the number that goes on the resume bullet.

---

## How to run

```bash
# baseline
python -m eval.run --config eval/configs/bm25_only.yaml

# dense only
python -m eval.run --config eval/configs/dense_only.yaml

# hybrid (BM25 + dense + RRF)
python -m eval.run --config eval/configs/hybrid.yaml

# full pipeline
python -m eval.run --config eval/configs/hybrid_rerank.yaml
```

Each run:
1. Loads the config.
2. Iterates all 100 queries.
3. Computes metrics.
4. Writes a JSON report to `eval/results/{timestamp}_{config_name}.json`.
5. Appends a summary row to `eval/results/history.jsonl` for regression tracking.

---

## Continuous evaluation

- Run the eval on every retrieval-code change. Treat a recall drop like a test failure.
- Wire the eval runner into Langfuse: each query's trace is tagged with `eval_run_id`, so you can inspect specific failures in the Langfuse UI.

---

## What NOT to eval (yet)

- LLM answer quality in chat. That's a separate eval (LLM-as-judge or human) and can come later.
- End-to-end user satisfaction. Retrieval quality is the leading indicator; ship that first.

---

## What to put in the README

1. One-line project pitch.
2. The ablation table (above).
3. One-paragraph explanation of why each row is different from the row above it.
4. Architecture diagram.
5. How to run locally.
6. Honest gaps ("eval set is synthetic-with-hand-edits; corpus is 400 notes; not tested on adversarial queries; ...").

The "honest gaps" section is a strong signal to interviewers that you know what you don't know. Include it.
