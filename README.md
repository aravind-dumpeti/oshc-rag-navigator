# OSHC Navigator (Group 55)

A retrieval-augmented assistant that answers international students' questions about their Overseas Student Health Cover, using only **their own insurer's** policy documents, and cites the page each answer came from.

**Team:** Aman Dubey · Bharath Narani · Tanishka Sahni · Aravind Dumpeti · Sneha Chaudhary

## How to run

Requirements: Python 3.11 and [Ollama](https://ollama.com) (free, runs the AI model on your laptop).

```bash
# 1. models (once)
ollama pull llama3.2
ollama pull nomic-embed-text

# 2. Python packages (once)
pip install -r requirements.txt
#    on an Intel-Anaconda Mac, if "cryptography" fails to build:
#    pip install --only-binary=:all: cryptography   then run the line above again

# 3. build the search index from the PDFs in data/raw (about 30 s)
python rag_pipeline.py build

# 4a. ask questions in the terminal
python rag_pipeline.py chat --provider allianz

# 4b. or start the web API (website coming in the next commit)
uvicorn api:app --port 8000
```

Other useful commands:

| Command | What it does |
|---|---|
| `python rag_pipeline.py compare-all "What is the waiting period for pre-existing conditions?"` | Same question answered for every insurer, side by side |
| `python tools/pipeline_check.py --answers` | Quick quality check on 14 test questions |
| `python evaluate.py --gold gold_set.csv` | Full evaluation: filtered vs unfiltered |
| `python tools/significance.py --by-category` | Statistical test on the evaluation results |
| `python -m pytest tests -q` | Automated tests |

## Repository map

| Path | Owner | What it is |
|---|---|---|
| `rag_pipeline.py` | Pipeline | Ingestion, hybrid retrieval with provider filtering, generation, citation and figure checks |
| `api.py` | Pipeline | Web API used by the website |
| `data/raw/<insurer>/` | Data | Policy PDFs: Allianz, Bupa, Medibank, Department of Health |
| `evaluate.py`, `gold_set.csv`, `pipeline_adapter.py` | Evaluation | Evaluation harness and test questions |
| `tools/` | Pipeline / Evaluation | Quality check, significance test, answer export for human grading |
| `tests/` | Pipeline | Automated tests |
| `PIPELINE.md` | Pipeline | Full design notes and results |

---

## Evaluation framework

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
- `metrics.csv` / `metrics.md`- the comparison table
- `raw_filtered.json` / `raw_unfiltered.json` - every question, every retrieved chunk

## The metrics

| Metric | What it measures |
|---|---|
| `retrieval_hit_rate` | Did we retrieve the chunk that actually contains the answer? Headline number. |
| `page_hit_rate` | Looser version, scored on page rather than exact chunk. Survives re-chunking. |
| `answer_rate` / `unanswered_rate` | How often the system answered at all. Matches the Walert metric. |
| `correct_refusal_rate` | On questions the documents can't answer, did it admit it? |
| `hallucination_risk` | Inverse of the above - unanswerable questions it answered anyway. |
| `provider_leak_rate` | Retrieved chunks from the wrong insurer. Should be high unfiltered, zero filtered. |
| `cross_provider_hit` | Hit rate on questions where insurers genuinely disagree. Where filtering should show the biggest gain. |

## Question set design

40 questions, deliberately mixed:

- **22 normal** - straightforward, answer sits in one provider's document
- **12 cross-provider** - six questions asked of two insurers each, where the
  correct answers differ. These carry the project's argument.
- **6 unanswerable** - plausible student questions the documents don't address,
  to test that the system refuses rather than inventing an answer

## Status

Ground truth annotation in progress. `reference_pages` and `expected_answer`
are empty until the policy PDFs are read. `retrieval_hit_rate` reports 0% until
then - expected, not a bug.

