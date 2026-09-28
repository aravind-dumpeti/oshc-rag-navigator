# Evaluation framework

Measures whether the OSHC RAG system actually works, and by how much provider
filtering improves it.

## Files

| File | Purpose |
|---|---|
| `evaluate.py` | The harness - runs the question set, scores it, writes comparison tables |
| `gold_set.csv` | 40 test questions across 3 categories |
| `pipeline_adapter.py` | Interface to the retrieval pipeline. Includes a mock fallback so evaluation runs before the pipeline is ready. |

## Run

```bash
python evaluate.py --gold gold_set.csv
python evaluate.py --gold gold_set.csv --ablate    # sweeps top-k = 3, 5, 8
```

Outputs to `results/`:
- `metrics.csv` / `metrics.md` - the comparison table
- `raw_filtered.json` / `raw_unfiltered.json` - every question, every retrieved chunk

## The metrics

| Metric | What it measures |
|---|---|
| `retrieval_hit_rate` | Did we retrieve the chunk that actually contains the answer? Headline number. |
| `page_hit_rate` | Looser version, scored on page rather than exact chunk. Survives re-chunking. |
| `answer_rate` / `unanswered_rate` | How often the system answered at all. Matches the Walert metric. |
| `correct_refusal_rate` | On questions the documents can't answer, did it admit it? |
| `hallucination_risk` | Inverse of the above — unanswerable questions it answered anyway. |
| `provider_leak_rate` | Retrieved chunks from the wrong insurer. Should be high unfiltered, zero filtered. |
| `cross_provider_hit` | Hit rate on questions where insurers genuinely disagree. Where filtering should show the biggest gain. |

## Question set design

40 questions, deliberately mixed:

- **22 normal** — straightforward, answer sits in one provider's document
- **12 cross-provider** — six questions asked of two insurers each, where the
  correct answers differ. These carry the project's argument.
- **6 unanswerable** — plausible student questions the documents don't address,
  to test that the system refuses rather than inventing an answer

## Status

Ground truth annotation in progress. `reference_pages` and `expected_answer`
are empty until the policy PDFs are read. `retrieval_hit_rate` reports 0% until
then — expected, not a bug.

## Note

Built with AI assistance (Claude) as a scaffold, then adapted. Declared on the
Bounded Use of AI form.
