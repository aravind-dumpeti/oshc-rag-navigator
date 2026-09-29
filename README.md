# OSHC Navigator (Group 55)

A retrieval-augmented assistant that answers international students' questions about their Overseas Student Health Cover, using only **their own insurer's** policy documents, and cites the page each answer came from. If the documents don't say, it says so and gives the insurer's phone number instead of guessing.

**Team:** Aman Dubey · Bharath Narani · Tanishka Sahni · Aravind Dumpeti · Sneha Chaudhary

## How to run

You need to install three things once: **Python**, **Ollama** (runs the AI model locally) and the
project's Python libraries. After that, starting the website is two commands.

**Computer requirements:** Mac or Windows 10/11, **8 GB RAM or more**, about **5 GB free disk space**.

### Step 1 - Install Python 3.11 (once)

| Mac | Windows |
|---|---|
| Download **Python 3.11** from https://www.python.org/downloads/ and run the installer. | Download **Python 3.11** from https://www.python.org/downloads/ and run the installer. **Tick "Add python.exe to PATH"** on the first screen. |
| Check it worked in **Terminal**: `python3 --version` | Check it worked in **Command Prompt**: `python --version` |

Python 3.10, 3.11 or 3.12 all work. (If you already use Anaconda, that's fine too - see the tip at the end of Step 4.)

### Step 2 - Install Ollama and download the models (once)

1. Download Ollama from **https://ollama.com/download** (Mac or Windows) and install it. It then runs quietly in the background (llama icon in the menu bar / system tray).
2. Open Terminal (Mac) or Command Prompt (Windows) and download the two models (about 2.3 GB, takes a few minutes):

```
ollama pull llama3.2
ollama pull nomic-embed-text
```

- `llama3.2` writes the answers.
- `nomic-embed-text` turns text into vectors for the search.

### Step 3 - Get the project

Either **Code → Download ZIP** on GitHub and unzip it, or:

```
git clone https://github.com/aravind-dumpeti/oshc-rag-navigator.git
```

Then open Terminal / Command Prompt **inside the project folder**:

- **Mac:** `cd ` (with a space), drag the folder into the Terminal window, press Enter.
- **Windows:** open the folder in File Explorer, click the address bar, type `cmd`, press Enter.

### Step 4 - Create a virtual environment and install the libraries (once)

**Mac (Terminal):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (Command Prompt):**
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

You'll see `(.venv)` at the start of the line - that means it's active. The libraries installed are:
`numpy`, `pypdf`, `pdfplumber` (reading PDFs and tables), `scikit-learn` (keyword search),
`fastapi` + `uvicorn` (the website server), `pytest`, `reportlab`, `httpx` (tests).

> **Using Anaconda instead?** `conda create -n oshc python=3.11 -y`, then `conda activate oshc`, then `pip install -r requirements.txt`.

### Step 5 - Build the search index (once, ~30 seconds)

Reads every policy PDF in `data/raw/` and indexes it. Re-run this only when PDFs are added or changed.

```
python rag_pipeline.py build
```

(On Mac, if `python` isn't found, use `python3` - inside the `.venv` both work.)

You should see each document listed and finish with `Done: 880 chunks ...`.

### Step 6 - Start the website

```
uvicorn api:app --port 8000
```

Open **http://localhost:8000** in your browser (Chrome, Safari or Edge). Pick your insurer and ask a question.
Press **Ctrl + C** in the terminal to stop it.

The first answer takes ~10-20 seconds while the model loads; after that about 5 seconds each.

### Every time after that

Only two steps - open a terminal in the project folder, then:

| Mac | Windows |
|---|---|
| `source .venv/bin/activate` | `.venv\Scripts\activate` |
| `uvicorn api:app --port 8000` | `uvicorn api:app --port 8000` |

(Make sure Ollama is running - open the Ollama app if the website's status pill is red.)

---

## Other things you can run

All from the project folder with the environment active.

```bash
# ask from the terminal instead of the website
python rag_pipeline.py chat --provider bupa            # bupa | medibank | allianz
python rag_pipeline.py compare-all "What is the waiting period for pre-existing conditions?"

# checks
python -m pytest tests -q                              # 61 automated tests, ~5 seconds
python tools/pipeline_check.py --answers               # 14 real student questions, checked end to end

# evaluation (fills the website's "Test results" tab)
python evaluate.py --gold gold_set.csv
python tools/significance.py --by-category
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ollama: command not found` / website says Ollama isn't running | Open the Ollama app (it must be running in the background), then try again. |
| `model "llama3.2" not found` | Run `ollama pull llama3.2` and `ollama pull nomic-embed-text`. |
| `No documents found` | You're not in the project folder, or `data/raw/` is empty. `cd` into the folder that contains `rag_pipeline.py`. |
| `python` not recognised (Windows) | Reinstall Python and tick **"Add python.exe to PATH"**, or use `py` instead of `python`. |
| `...activate cannot be loaded because running scripts is disabled` (PowerShell) | Use **Command Prompt** instead of PowerShell, or run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. |
| `Failed building wheel for cryptography` (older Macs) | `pip install --only-binary=:all: cryptography`, then `pip install -r requirements.txt` again. |
| `ModuleNotFoundError` | The environment isn't active - run the `activate` line from Step 4 again. |
| `address already in use` (port 8000) | Another copy is running. Close it, or use `uvicorn api:app --port 8001` and open http://localhost:8001. |
| "Test results" tab is empty | Run the two evaluation commands above, then refresh the page. |
| Answers are very slow | Close other heavy apps; the model needs ~4 GB of free memory. |

---

## Repository map

| Path | Owner | What it is |
|---|---|---|
| `rag_pipeline.py` | Pipeline | Ingestion, hybrid retrieval with provider filtering, generation, citation and figure checks |
| `api.py` | Pipeline | Web API used by the website (API docs at http://localhost:8000/docs) |
| `web/index.html` | Frontend | The website (plain HTML/CSS/JS, no build step) |
| `data/raw/<insurer>/` | Data | Policy PDFs: Allianz, Bupa, Medibank, Department of Health |
| `data/superseded/` | Data | Older policy versions, kept for the record and not indexed |
| `evaluate.py`, `gold_set.csv`, `pipeline_adapter.py` | Evaluation | Evaluation harness and test questions |
| `tools/` | Pipeline / Evaluation | Quality check, significance test, answer export for human grading |
| `tests/` | Pipeline | Automated tests |
| `PIPELINE.md` | Pipeline | Full design notes and results |
| `FRONTEND.md` | Frontend | Website features, demo script, user-test plan |

`index/` and `results/` are created on your computer when you run the commands above; they are not stored in Git.
To add a policy document, put the PDF in `data/raw/<insurer>/` and run `python rag_pipeline.py build` again.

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

