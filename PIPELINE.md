# Pipeline: retrieval and generation

Owner: Aravind Dumpeti. File: `rag_pipeline.py`.

This is the engine that turns a question and a provider into an answer with sources. The evaluation harness (`evaluate.py`, via `pipeline_adapter.py`) and the frontend both call it.

```
 INDEXING (once)                                   QUERY (every question)

 PDFs ─▶ column-aware text ─┐                      student question
         tables, row by row ┤                            │  "script", "paramedics", "back home"
                            ▼                            ▼
   clean: headers/footers, contents pages      expand with policy words ("prescription",
          page numbers, section headings        "ambulance", "pre-existing condition")
                            │                            │
                            ▼                            ▼
   chunks (~500 chars, one page each,          provider filter, applied BEFORE ranking
          each knows its section)                        │
                            │                  ┌─────────┴─────────┐
                            ▼                  ▼                   ▼
   embed "insurer | section | text"       dense (nomic)        BM25 keywords
   + BM25 keyword index                        └──── RRF fusion ───┘
                                                         │  (optional cross-encoder re-rank)
                                                         ▼
                                     top-k chunks + the chunk after each one
                                                         │
                                                         ▼
                                     llama3.2, temperature 0: answer only from
                                     passages, cite [n], else refuse
                                                         │
                                                         ▼
                                     answer streamed word by word
                                                         │
                                                         ▼
                                     checks: cites a source? every $/%/number
                                     found in the cited text? mixes insurers?
```

Files: `rag_pipeline.py` (the engine), `api.py` (web API for the frontend), `tools/pipeline_check.py` (quick checks), `tests/` (23 automated tests).

## 1. Setup (once)

```bash
# Ollama: install from https://ollama.com, then
ollama pull llama3.2
ollama pull nomic-embed-text

pip install -r requirements.txt
```

## 2. Put the documents in

```
data/raw/
  medibank/   Medibank_OSHC_Member_Guide.pdf, Essentials_OSHC_Cover_Summary.pdf
  allianz/    IMP3731 OSHC Standard Policy July 2026.pdf
  bupa/       oshc-important-information.pdf, 10311-oshc-brochure.pdf, ...
  government/ Dept of Health OSHC requirements      (optional, provider-neutral)
```

The folder name is the provider label. There's no need to rename files.

**Recommended additions (Data - Bharath).** The brief allows "any publicly available dataset… as long as the use of the data… is well justified", and recommends "a handful of documents". Aim for about 10-12 official documents in total:

| Document | Folder | Justification |
|---|---|---|
| [Department of Health OSHC fact sheet](https://www.health.gov.au/resources/publications/overseas-student-health-cover-oshc-fact-sheet?language=en) | `government/` | The rules every insurer must follow; promised in Milestone 1 |
| [OSHC explanatory guidelines for consumers](https://www.health.gov.au/resources/publications/overseas-student-health-cover-oshc-explanatory-guidelines-for-consumers?language=en) | `government/` | Plain-English statement of minimum cover (check it is still current: dated 2020) |
| [Medibank Comprehensive OSHC brochure](https://www.medibank.com.au/content/dam/client/documents/pdfs/OSHC_Brochure.pdf) | `medibank/` | Students on Medibank's higher cover level |

After adding files, run `python rag_pipeline.py build` and then `stats`, and check that each new document produced text chunks.

**Government documents** (`data/raw/government/`) apply to every insurer. The chat and web API (`answer()`) search the chosen insurer **plus** government documents, and the prompt tells the model to say when a fact is a government rule. `run_query()` (what `evaluate.py` uses) keeps `include_shared` off, so the provider-leak metric stays strict. If Evaluation wants government documents in the evaluated system too, set `OSHC_INCLUDE_SHARED=1` and count `government` as not a leak.

If Bharath (Data) supplies cleaned, labelled chunks instead, put them in `data/chunks/*.jsonl`, one JSON object per line:

```json
{"provider": "bupa", "document": "bupa_oshc_policy.pdf", "page": 12, "text": "...", "section": "Waiting periods"}
```

`chunk_id` and `section` are optional. The pipeline uses `data/raw/` if it contains files. Otherwise it uses `data/chunks/`.

**Page numbers are PDF page positions** (the 1st page of the file is 1), not the number printed in the footer. Tanishka's `reference_pages` in `gold_set.csv` must use the same convention. The `find` command below prints the page for you.

### Current corpus (9 documents, 29 Sep)

| Provider | Document | Cover level | Pages | Text chunks | Table chunks |
|---|---|---|---|---|---|
| Medibank | Medibank_OSHC_Member_Guide.pdf | all levels | 37 | 220 | 7 |
| Medibank | Essentials_OSHC_Cover_Summary.pdf | Essentials | 5 | 27 | 8 |
| Medibank | Medibank_Comprehensive_OSHC_Brochure.pdf (Feb 2026) | Comprehensive | 16 | 74 | 20 |
| Allianz | IMP3731 OSHC Standard Policy July 2026.pdf (effective 1 July 2026; replaces the older IMP3314 edition) | Standard | 32 | 119 | 6 |
| Bupa | oshc-important-information.pdf | all levels | 12 | 133 | 6 |
| Bupa | 10311-oshc-brochure.pdf | all levels | 9 | 72 | 8 |
| Bupa | Overseas_Student_Health_Cover-product-info.pdf | all levels | 4 | 33 | 0 |
| Government | DoH_OSHC_Fact_Sheet.pdf (Department of Health, Disability and Ageing, 2026) | - | 3 | 19 | 0 |
| Government | DoH_OSHC_Explanatory_Guidelines.pdf (about 2020) | - | 18 | 128 | 0 |

In total: 136 pages, 880 chunks. The Allianz policy was updated on 29 Sep to the edition effective 1 July 2026 (IMP3731, sourced by Bharath from allianzcare.com.au): the older IMP3314 edition was laid out as two-page spreads and still listed limits that applied "before 1 January 2023". Retrieval on the development check is unchanged (14/14). The explanatory guidelines are about 2020 (they cite the 2018 Rules), so specific rules may have changed since. The 2026 fact sheet is the current government summary; treat the guidelines' age as a stated limitation. The Word copies of the government documents are kept in `WIL PROJECT/extra_word_copies/` and are not indexed.

These counts are at chunk size 500. Every PDF has a text layer, so no OCR is needed.

Confirmed differences between insurers (good candidates for the cross-provider questions):
- **Pre-existing condition waiting period:** Allianz counts its 12 months from the *later* of arrival in Australia or the visa grant date (policy p.6). Medibank counts from when you became insured (cover summary p.3).
- **Pregnancy:** Medibank has no pregnancy waiting period if the policy lasts 2 years or more, and 12 months if it is shorter (cover summary p.3).
- **Psychiatric pre-existing conditions:** Bupa says its standard 2-month waiting period is "not enforced until further notice" (brochure p.3).
- **Ambulance:** Bupa pays only when the provider describes the transport as an "Emergency" (brochure p.3). Allianz pays when it is "medically necessary for admission to hospital or for emergency treatment" (policy p.4).

## 3. Build and use

```bash
python rag_pipeline.py build                        # a few minutes with Ollama embeddings
python rag_pipeline.py stats                        # chunks per provider / document / kind
python rag_pipeline.py ask "How much does a script cost at the chemist?" --provider medibank
python rag_pipeline.py compare "How long is the pre-existing condition waiting period?" --provider allianz
python rag_pipeline.py chat --provider medibank     # remembers the conversation; ':p bupa' switches provider, ':new' clears
python rag_pipeline.py compare-all "What is the waiting period for pre-existing conditions?"   # every insurer, side by side
python rag_pipeline.py find "waiting period" --provider bupa    # chunk ids + pages, for annotating gold_set.csv
python tools/pipeline_check.py --ablate             # quick retrieval check, see section 7
python tools/pipeline_check.py --answers            # also checks the LLM's answers
python tools/pipeline_check.py --models llama3.2,qwen2.5:3b     # compare models side by side
uvicorn api:app --port 8000                         # web API for the frontend, see section 5
```

`ask` and `chat` print the answer as it is written. `compare` shows the unfiltered and filtered answers side by side. Use it to pick the demo question where filtering visibly fixes the answer. In the output, `*` marks the passages the answer actually cited.

## 4. The contract (what other people call)

```python
import rag_pipeline as rp

r = rp.run_query("Is physiotherapy covered?", provider="medibank", top_k=5)
# provider=None  -> baseline, searches all insurers
# r = {
#   "answer":    "...[1]...",
#   "refused":   False,
#   "refusal_reason": None | "low_retrieval_score" | "model_declined" | "recommendation_request" | "small_talk",
#   "chunks":    retrieved, rank order: [{"chunk_id","provider","document","page","text","score"}, ...]
#   "sources":   only the chunks the answer cites, plus "section" and "n"   <- show these in the UI
#   "citations": [1, 3],
#   "grounded":  True,     # False = the answer cites nothing; show a warning
#   "verified":  True,     # cites something AND every $ / % / number in the answer is in the cited text
#   "unverified_numbers": [],          # e.g. ["$50"] if the model wrote a figure its sources don't contain
#   "cited_providers": ["medibank"], "mixed_providers": False,   # attribution check (Department of Health doesn't count as a second insurer)
#   "standalone_question": None,       # how a follow-up was understood, when history is given
#   "repaired_from": "...",            # only present if the first answer had a wrong figure and was corrected
#   refusal_reason can also be "recommendation_request" ("which insurer is best?")
#   "note":      None | "The question mentions Medibank, but answers come from Bupa's documents only."
#   "provider":  "medibank",
#   "search_query": "... (expanded query actually searched)",
#   "settings":  {...the settings actually used...},
#   "latency_s": 2.4,
# }

rp.answer(q, provider, history=[...])   # for the frontend: follow-ups work, and if no provider
                                        # is picked but the question names one, that one is searched
for ev in rp.answer_stream(q, provider):   # streaming: "sources" event, then "token"s, then "done"
    ...
rp.compare_providers(q)  # {"rows": [{"provider", "answer", "sources", "verified"}, ...]} one row per insurer
rp.list_providers()      # ['allianz', 'bupa', 'medibank']  -> dropdown
rp.warmup()              # load models once at app start so the first question is fast
```

`chunks` keeps exactly the six fields `pipeline_adapter.RetrievedChunk` expects, so `evaluate.py` works unchanged. Provider names are forgiving: `"Allianz Care"`, `"allianz"` and `"AllianzCare"` all work. `"all"` or `None` means unfiltered. `run_query` never auto-detects the provider, so the unfiltered baseline stays unfiltered.

## 5. Web API for the frontend (`api.py`)

```bash
uvicorn api:app --port 8000
# open http://localhost:8000/docs to try it in the browser
```

| Endpoint | What it returns |
|---|---|
| `GET /health` | whether the models are loaded, and which models are in use |
| `GET /providers` | `[{"id": "allianz", "name": "Allianz Care"}, ...]` for the dropdown |
| `POST /ask` | the full result as JSON (same fields as `run_query`, minus the raw chunks) |
| `POST /compare` | `{"question": "..."}` → one answer per insurer, each from its own documents only (the "compare insurers" view) |
| `GET /documents/{provider}/{file}` | the policy PDF itself. Every source has a `url` such as `/documents/bupa/10311-oshc-brochure.pdf#page=3`; link to it and the browser opens the PDF at the cited page |
| `POST /ask/stream` | Server-Sent Events: `sources` first, then `token` events (the answer word by word), rarely a `replace` event (the corrected answer, if a figure was wrong), then `done` with the full result |

Request body: `{"question": "...", "provider": "bupa" or null, "history": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`

Minimal JavaScript for a frontend:

```js
// simple: wait for the whole answer
const r = await fetch("http://localhost:8000/ask", {method: "POST",
  headers: {"Content-Type": "application/json"},
  body: JSON.stringify({question, provider, history})}).then(x => x.json());
// r.answer, r.sources[i].provider / .document / .page, r.note, r.verified, r.refused

// streaming: show words as they arrive
const res = await fetch("http://localhost:8000/ask/stream", {method: "POST",
  headers: {"Content-Type": "application/json"}, body: JSON.stringify({question, provider, history})});
const reader = res.body.getReader(); const dec = new TextDecoder(); let buf = "";
while (true) {
  const {value, done} = await reader.read(); if (done) break;
  buf += dec.decode(value, {stream: true});
  let i; while ((i = buf.indexOf("\n\n")) >= 0) {
    const block = buf.slice(0, i); buf = buf.slice(i + 2);
    const ev = JSON.parse(block.split("\n").find(l => l.startsWith("data: ")).slice(6));
    if (ev.type === "sources") showSources(ev.chunks);
    if (ev.type === "token")   appendText(ev.text);
    if (ev.type === "replace") setText(ev.text);        // corrected answer replaces the streamed one
    if (ev.type === "done")    finalise(ev.result);   // citations, verified, note
  }
}
```

What the UI should show: the answer; under it the **cited** sources (`sources`: insurer, document, page), each a link to `"http://localhost:8000" + source.url` so one click opens the PDF at that page; `note` when present; a small warning when `verified` is false; the refusal line as a friendly "not in your policy documents" message when `refused` is true.

## 6. Settings (all adjustable without editing code)

| Setting | Default | Env var | What it does |
|---|---|---|---|
| chunk_size | 500 | `OSHC_CHUNK_SIZE` | characters per chunk (matches Milestone 1) |
| chunk_overlap | 50 | `OSHC_CHUNK_OVERLAP` | characters carried into the next chunk |
| tables | on | `OSHC_TABLES` | also index tables row by row |
| top_k | 5 | `OSHC_TOP_K` | chunks retrieved |
| retriever | hybrid | `OSHC_RETRIEVER` | `hybrid` (dense + BM25), `dense`, `bm25` |
| expand_query | on | `OSHC_EXPAND_QUERY` | add policy words for student words before searching |
| rewrite_query | off | `OSHC_REWRITE_QUERY` | the LLM rewrites the question into policy wording first (slower) |
| reranker | none | `OSHC_RERANKER` | `cross-encoder` re-ranks the top 20 (needs sentence-transformers) |
| neighbors | 1 | `OSHC_NEIGHBORS` | following chunks added to each passage the LLM sees |
| max_context_chars | 6000 | `OSHC_MAX_CONTEXT` | cap on passage text sent to the LLM (less = faster) |
| dedupe | 0.95 | `OSHC_DEDUPE` | drop near-duplicate chunks (same table in two PDFs); 0 = off |
| max_answer_tokens | 350 | `OSHC_MAX_ANSWER_TOKENS` | longest answer the LLM may write |
| keep_alive | 30m | `OSHC_KEEP_ALIVE` | keep models loaded in memory between questions |
| guard_recommendations | on | `OSHC_GUARD_RECOMMENDATIONS` | "which insurer is best/cheapest/should I choose" gets a fixed honest reply, not the LLM |
| repair | on | `OSHC_REPAIR` | if an answer states a figure not in its sources, ask the LLM once to correct it |
| min_score | 0 (off) | `OSHC_MIN_SCORE` | refuse without asking the LLM if the best chunk scores lower |
| include_shared | off | `OSHC_INCLUDE_SHARED` | when filtering, also allow `government/` docs |
| embedder | ollama | `OSHC_EMBEDDER` | `ollama` (nomic-embed-text), `st` (sentence-transformers), `tfidf` |
| llm | ollama | `OSHC_LLM` | `none` = retrieval only, no LLM call (fast) |
| llm_model | llama3.2 | `OSHC_LLM_MODEL` | any Ollama chat model (see "Choosing the model" below) |

Three ways to override: an env var (`OSHC_RETRIEVER=dense python evaluate.py`), a function argument (`run_query(q, top_k=3, chunk_size=800, retriever="bm25", expand=False)`), or a CLI flag (`--top-k 3 --retriever bm25 --no-expand --rewrite`).

Each chunk size gets its own index folder (`index/v2_<embedder>_cs500_ov50/`), so a sweep never overwrites another size. A missing size is built automatically the first time it is used. To pre-build several: `python rag_pipeline.py build --chunk-size 300,500,800`.

### Choosing the model

Check memory with `sysctl hw.memsize` (8589934592 = 8 GB). On **8 GB**, use a 3B model: compare `llama3.2` with `qwen2.5:3b`, which is the same size and usually better at reading tables and following rules. On **16 GB or more**, also try `qwen2.5:7b`.

```bash
ollama pull qwen2.5:3b
python tools/pipeline_check.py --models llama3.2,qwen2.5:3b
```

Keep whichever gets more answers correct at an acceptable speed, then set it with `export OSHC_LLM_MODEL=qwen2.5:3b` or change the default in `SETTINGS`. The comparison table is itself a model ablation for the report.

**Result on the team laptop (8 GB, v3.3, 29 Sep):**

| Model | Automatic check | Correct on manual reading | Cites a source | Avg time |
|---|---|---|---|---|
| llama3.2 (3B) | 10/14 | about 13/14 | 13/14 | 5.1 s |
| qwen2.5:3b | 10/14 | about 8/14 | 14/14 | 5.3 s |

qwen2.5:3b refused three answerable questions, wrongly said pregnancy was covered "straight away", invented a "$100 per consultation" family rate for counselling, and wrote prompt text ("Answer:", "[n]") into its answers. llama3.2's remaining real error was an incomplete answer (the claim deadline without "two years"). **llama3.2 stays the default.** The automatic check was then loosened to accept correct wordings it had missed ("12-month", "do not have to wait").

## 7. Notes for Evaluation (Tanishka)

- **Fast retrieval-only runs.** `OSHC_LLM=none python evaluate.py` skips the LLM, so hit rate, page hit rate and leak rate run in seconds. Refusal metrics need the real LLM.
- **Extra ablations** that are available with no code changes: `OSHC_RETRIEVER=dense|bm25|hybrid`, `OSHC_EXPAND_QUERY=0`, `OSHC_TABLES=0`, `OSHC_NEIGHBORS=0`. The provider filter stays the headline ablation.
- **LLM answers are cached** (`index/llm_cache.json`) at temperature 0 with a fixed seed. Re-runs give identical answers. Delete the file after changing the prompt or model.
- **Chunk-size ablation.** `pipeline_adapter.query(..., chunk_size=800)` now passes the size through (it was being dropped).
- **Tuning `min_score`.** Compare `chunks[0].score` for unanswerable vs answerable questions in `results/raw_*.json`, pick a threshold between the two, and report LLM-only refusal vs threshold + LLM.
- **Chunk ids change with chunk size.** For cross-size comparisons, use `page_hit_rate`. Table chunks have ids like `..._p006_t00_00`.
- **Automatic faithfulness proxies:** `grounded` (the answer cites at least one passage) and `verified` (every figure in the answer appears in the cited text). `cited_providers` / `mixed_providers` give an automatic provider-attribution metric: in unfiltered mode, count how often an answer draws on an insurer other than the student's.
- **Keep `history` empty for evaluation.** Follow-up rewriting is for the chat UI only.
- **Beware the mock.** `pipeline_adapter` silently uses a random mock when the index is missing, for example after a pipeline update changes the index version. `rag_pipeline` now prints a loud warning when that happens. Always run `python rag_pipeline.py build` before `evaluate.py`.
- **Human grading made quick.** `python tools/export_answers.py` answers every gold-set question in both modes and writes `results/answers_for_grading.csv`: answer, cited pages, whether the answer used the right insurer (`right_insurer`, automatic) and whether its figures are verified (automatic), plus empty `correct` / `faithful` / `notes` columns for graders. Rows are sorted by question so both modes sit together. Grade before looking at the `mode` column, then run `python tools/export_answers.py --summarise results/answers_for_grading.csv` for the table.
- **Significance testing.** After `evaluate.py`, run `python tools/significance.py --by-category`. It reads `results/raw_*.json` (evaluate.py itself is unchanged) and, for each metric, gives both rates, the difference with a 95% bootstrap confidence interval, and an exact McNemar test on the paired questions. It refuses to run on mock results. Output is written to `results/significance.md`, ready to paste into the report. For other pairs, e.g. top-k 3: `--a raw_unfiltered_k3.json --b raw_filtered_k3.json`.

## 8. Development check (not the evaluation)

`tools/pipeline_check.py` has 14 student-style questions whose answers I found by reading the PDFs. A question passes if the expected answer text (e.g. "$30", "12 months", "not enforced") is in the top 5 chunks, or in what the LLM is shown. It exists so a pipeline change can be checked in seconds. It is **not** the gold set and not a result for the report: it is small, and it was written by the same person who built the pipeline.

Measured on the team laptop with Ollama `nomic-embed-text`, provider-filtered, top-5 (29 Sep):

| Setup | Answer in retrieved chunks | Answer in LLM context |
|---|---|---|
| All components on (hybrid retrieval) | 13/14 | 13/14 |
| Dense (embedding) retrieval only | 12/14 | 12/14 |
| BM25 keyword retrieval only | 13/14 | 13/14 |
| Without query expansion | 10/14 | 11/14 |
| Without neighbour chunks | 13/14 | 13/14 |
| Without table extraction | 13/14 | 13/14 |

For comparison, the first version (keyword-style retrieval, no expansion, no tables, no sections) found 5/14.

Answer check on the laptop with 9 documents (v3.6, llama3.2): 11/14, 5.2 s per answer. The claim deadline ("within two years") and GP waiting period were now correct. The remaining errors: Bupa's psychiatric waiting period without "not enforced"; GP share given as 85% (from the scrambled table text, fixed in v3.7); and the medicines limit given as the Comprehensive figure (mixed cover levels, fixed in v3.7).

Answer check, v3.7 (9 documents, llama3.2, laptop): **12/14 automatic, 14/14 cite a source, 14/14 figures verified, 5.7 s per answer.** Read by hand, 13/14 were correct. Pregnancy was right but opened with a misleading "Yes" (v3.8 makes "it depends" answers start that way). The claim deadline missed "two years" in this run; the model is not fully consistent on that question. Now correct: Bupa's waived psychiatric waiting period, the GP share (100%), the medicines limit ($500 Essentials), and the counsellor answer naming "Comprehensive OSHC".

**A prompt change that made things worse (v3.8, reverted in v3.8.1).** v3.8 made two prompt rules stricter: "start with *It depends on…*" and "add *The documents don't name X specifically*". The automatic score stayed at 12/14, but read by hand only about 9/14 were right. The 3B model overused both phrases: it said the crown waiting period was "2 months", claimed there was no psychologist annual limit, and answered the claim-deadline question with an invented "it depends". One of those wrong answers even passed the automatic string check. Both rules were reverted to the v3.7 wording, and the deadline check now needs "within two years". Lessons: with a small model every prompt change needs a before/after answer check, and automatic string checks need manual reading alongside them.

After adding the 3 new documents (9 in total, v3.6), the keyword-style build still finds the answer for 14/14 once wide-table labels were shortened and the GP expansion narrowed. Before those two fixes it was 13/14, because the new Medibank Extras table crowded out the GP answer. Re-run on the laptop with Ollama embeddings.

Query expansion gives the largest gain: students write "script", "paramedics" and "back home", while the policies say "prescription medicine", "ambulance" and "pre-existing condition". Hybrid retrieval beats dense-only by one question. Tables and neighbour chunks make no difference on this small set; they are aimed at answer quality, which `--answers` checks. The remaining miss ("Do I have to wait before I can go to a GP?") needed a table cell that reads "None"; v3.3 rewrites that table as sentences.

Answer check (`--answers`, llama3.2, v3.2, team laptop): 9/14 passed the automatic string check at 5.1 s per answer. Read by hand, 11/14 were correct: two "fails" were right answers worded differently, and the check now accepts those wordings. The three real errors were a policy-length assumption (pregnancy), an incomplete answer (the claim deadline's two years) and the GP table. v3.3 targets all three. One correct answer ("$30") was flagged only because it cited the wrong passage number, which citation correction now handles. Re-run after any pipeline change, and record results before and after.

**v3.9 (29 Sep, with the website). Answer side only; ingestion, retrieval and the index are unchanged, so no rebuild is needed.**
- *Small talk* ("thanks", "are you sure?", "you have enough info right") gets a fixed reply (`refusal_reason = "small_talk"`). Before, the follow-up rewriter turned "you have enough info right" into "What is the purpose of OSHC?" and the model answered a question nobody asked.
- *Meta sentences* the model sometimes opens with ("You have enough information to answer the question.", "Based on the passages,") are removed.
- *Waiting periods*: the answer to "I had asthma before I came. Can I claim for it?" opened with "No, you cannot claim" when Allianz's policy only says no claims *during* a 12-month waiting period. First try: an extra prompt rule (rule 11). The before/after check showed no regression but also no effect: 11/14 both times, and llama3.2 still opened with "No". It was removed, so the prompt is exactly the validated v3.7 wording. Instead, a targeted repair (`needs_waiting_repair`, like the existing figure repair) asks the model once to rewrite the first sentence, but only when the answer opens with a flat "No", the question isn't about waiting itself, and the cited passages say the restriction applies during a waiting period. The repair is kept only if it no longer opens with "No", still cites a source and every figure verifies. The development check now uses that exact question and fails an answer starting with "No". Lesson, again: a 3B model follows a focused "fix this" request much better than an extra general rule.
- *Unsupported "No"*: the first real evaluation run showed only 3 of 6 unanswerable questions refused. The other three got a confident "No", e.g. "Does my cover include veterinary treatment for my pet?" → "No. Dental treatment, including veterinary treatment for pets, is not covered" (an invented sentence). `unsupported_no` turns a flat "No" into the helpful "not in your documents" reply when none of the question's key words (vets, pets, gym…) appear in the cited passages. A "No" the documents actually state (non-urgent ambulance, waiting periods) is kept. Re-run evaluate.py to measure the change in correct-refusal rate.
- *"It depends"*: "Yes [1][2]. If your policy is 2 years or longer, no waiting; if it is shorter, 12 months" opened with a misleading bare "Yes". When a bare Yes/No is followed by an answer that depends on a condition (two "if" clauses, or "if … otherwise/shorter/longer"), the lead becomes "It depends [1][2]." Citations are kept; nothing else is changed. It's a text rule, not a prompt rule (see the v3.8 lesson).
- *Glossary*: "non-emergency transport" now also searches the policies' own wording ("immediate professional attention is not required", "general patient transportation", "discharge"). Medibank's answer is on Member Guide p.25; before, the model said it wasn't in the documents.
- *After the Allianz update (July 2026 edition)*: the asthma answer became "Yes, you can claim for asthma" with no mention of the 12-month wait, misleading in the other direction. `missing_waiting_period` asks the model once to add the waiting period when the question is about a pre-existing condition, a retrieved passage states the waiting-period rule, and the answer never mentions waiting. The fix is kept only if it mentions the wait, cites a source and every figure verifies. The "It depends" rule was also tightened: it only rewrites a bare "Yes." / "No [1]." (it had turned "Yes, there is a deadline…" into "It depends. there is…").
- *Honest refusals after the update*: Allianz "How many days do I have to lodge a claim?" and "Is mental health treatment covered?" are now refused with the Allianz phone number. Neither Allianz edition states a claim time limit, and psychiatric care appears only in the waiting-period rules, so "not in your documents" is the correct answer (gold-set note for Evaluation).
- The pregnancy development check now accepts an answer that states the condition it depends on ("2 years") instead of requiring the word "pregnancy".
- *Strict grounding* (`OSHC_STRICT_GROUNDING`, on by default): after every repair has been tried, an answer that cites nothing, or states a figure its sources don't contain, is replaced by the "not in your documents" reply with the insurer's number (`refusal_reason = "unsupported_answer"`). Before, it was shown with a "treat with care" warning a student could miss. If only some sentences carry an unsupported figure, just those sentences are removed and the rest is kept, as long as what remains still cites a source and verifies. (The first strict version refused Allianz "Am I covered for vaccinations?" outright, although page 10 covers approved vaccinations: one bad sentence cost a correct answer.) Two helpers keep this from over-refusing: an uncited answer whose figures all appear in one retrieved passage is cited to that passage automatically (e.g. "the number is 1800 888 942"), and the model's own written page references ('on page 1 of the "….pdf" document') are removed, because the checked [n] citation replaces them.
- `mixed_providers` no longer counts a Department of Health page as a second insurer; "000" is not treated as a figure to verify.
- The API adds `retrieved` (passages per insurer, for the website's "whose documents it read" bar), `lock_provider`, and `GET /evaluation`, which reads `results/` for the website's Test results tab.

## 9. Design choices worth mentioning in the report

1. **Filter before ranking, not after.** Non-matching providers are masked out before the top-k is taken, for every retriever. A filtered query always returns k chunks from the chosen insurer and never returns another insurer's chunk.
2. **Column-aware PDF reading.** The brochures use 2-4 columns. The pipeline finds the vertical gaps on each page and reads column by column. Whole words are assigned to one column, so a word crossing a gap is never cut in half.
3. **Tables extracted row by row.** A table row becomes "Major dental - Waiting period: 12 months" instead of labels and values scattered across lines. This matters because waiting periods, limits and co-payments mostly live in tables.
4. **Section-aware chunks.** Headings are detected, chunks break at section boundaries where sensible, and each chunk is embedded as "Insurer | Section | text". A chunk that only says "12 months" still carries what it is about.
5. **Hybrid retrieval (dense + BM25, reciprocal rank fusion).** Embeddings handle paraphrase. BM25 catches exact policy terms, amounts and codes.
6. **Query expansion from student vocabulary.** A glossary of about 30 patterns maps everyday wording to policy wording before searching. The LLM still sees the student's own question. An optional LLM rewrite does the same job more flexibly.
7. **Neighbour context.** The LLM also sees the chunk after each hit, so footnotes and "except..." clauses that spill over are not lost.
8. **Chunks never cross a page boundary**, so every citation points to exactly one page. Contents pages, repeated headers and footers, and page numbers are removed.
9. **Provider-labelled context and a strict prompt.** Every passage is tagged `[n] Bupa - file.pdf, page 12 - section: ...`. The model must cite every fact and never attribute one insurer's terms to another.
10. **Abstention in two layers**, responding to Walert's finding that RAG rarely refuses Out-of-KB questions: an optional retrieval-score threshold, and an exact refusal line that is detected.
11. **Grounding check.** Citations are parsed. Only cited passages are shown as sources, and an answer with no citation is flagged `grounded: False`.
12. **Number verification.** Every dollar amount, percentage and count in the answer is checked against the text of the passages it cites. Unsupported figures are listed in `unverified_numbers`, so a wrong "$50" is caught before a student relies on it.
13. **Duplicate removal.** Insurers repeat the same table in several PDFs. Near-identical chunks (cosine ≥ 0.95) are dropped, so the top-k holds different evidence.
14. **Streaming, warm-up and a context cap** keep a 3B model on a laptop responsive: the first words appear within seconds.
15. **Follow-up questions.** With conversation history, "what about pregnancy?" is rewritten into a standalone question before searching. The rewritten question is shown to the user.
16. **No recommendations.** "Which insurer is best / cheapest / should I choose?" gets a fixed reply explaining that the documents can't support a recommendation, and offering to explain specific terms. The LLM is not asked, so it can't invent a ranking. This matches the Out-of-KB behaviour planned in Milestone 1 (question O2).
17. **Verify-and-repair.** If an answer contains a figure missing from its cited passages, the LLM is asked once to rewrite it using only figures that appear there. The correction is kept only if it has fewer unsupported figures, and the original is recorded in `repaired_from`.
18. **Typo-tolerant insurer names and a Medicare check.** "medibnk" and "alianz" are recognised. "Medicare" (the public system) is never mistaken for Medibank, but the user is asked whether they meant Medibank.
19. **General rules when the condition isn't named.** If the documents don't mention "skin allergy" but do say GP visits are covered, the answer gives that rule and says the condition isn't named, instead of a flat refusal. This targets the Inferred question type.
20. **Tables read as sentences.** A table whose header is a single title ("Waiting periods") becomes lines such as "Waiting periods: None for Out-of-hospital medical services (e.g GP consultations)", so each row carries its own meaning into retrieval and the prompt.
21. **Citation correction.** A small model often writes the right figure but cites the wrong passage number. If the figure appears in another retrieved passage, that passage is added to the sources (`citations_added`) rather than the answer being flagged.
22. **"It depends" answers.** When the answer depends on something the student hasn't said (policy length, prescription or not), the prompt asks for both cases instead of an assumption.
23. **Insurer comparison view.** The same question is answered separately from each insurer's own documents and shown side by side, with page citations. This is the honest alternative to recommending an insurer, and a direct demonstration that the policies differ.
24. **Clickable citations.** The API serves the policy PDFs, and every source links to the exact page, so a student can check the answer in one click.
25. **Automatic insurer switch.** If a student using the chat says "I'm with Bupa" while another insurer is selected, the answer comes from Bupa's documents and the chat switches insurer. The evaluation path (`run_query`) never switches.
26. **Footnote markers removed.** Bupa's PDFs glue footnote numbers onto words ("2 months1", "(obstetrics)2"). These confused the model and the number checker, so they are stripped. Real codes such as "Group A1" are kept.
27. **Helpful "I don't know".** When the documents don't answer, the reply names the insurer and gives its phone number with the page it came from, e.g. "You can ask Allianz Care directly on 13 OSHC (13 67 42) (policy, page 8)". Each number is re-checked against the indexed text of that insurer's own PDF before it is shown, so the refusal is still fully grounded.
28. **Missing-figure check.** If the question asks "how much / how long / is there a deadline / what is the limit" and the answer contains no figure although the passages do, the model is asked once to state it. This targets the observed claim-deadline failure.
29. **Government rules alongside the insurer's own documents** in the product, kept out of the strict evaluation.
30. **Short column labels in wide tables.** Medibank's Extras table has 7 columns; repeating full headers such as "Waiting period (before you can receive benefits)" on every row made 29 chunks all match "waiting period" and pushed the GP answer out of the top 5. Labels are now shortened ("Waiting period").
31. **Expansion adds synonyms, not neighbouring topics.** "GP" used to add "MBS fee bulk billing", which dragged fee pages into waiting-period questions. It now adds "general practitioner, GP consultations, out-of-hospital medical services" only. Fee words still come from cost questions ("how much", "pay").
32. **Clean tables replace their scrambled text.** When a table converts cleanly into row sentences, its area is removed from the page text. Otherwise the model saw two versions, e.g. "We will cover 100% of the Medicare provided by most General Benefits Schedule Fee…" next to the clean rows, and once answered "85%" for GP visits (the specialist rate). 79 duplicate scrambled chunks were removed.
33. **Cover levels.** Insurers sell more than one level of OSHC, with different limits: Medibank Essentials pays up to $500 a year for prescription medicines, Comprehensive up to $1,000. After the Comprehensive brochure was added, the model once gave the Comprehensive figure as if it applied to everyone. Every passage is now labelled with its cover level ("Medibank (Essentials OSHC)"), and the prompt requires each level's figure to be named separately. This is the same attribution problem as mixing insurers, one level down, and a finding worth reporting.
34. **Follow-ups keep the student's own words.** A rewritten follow-up once dropped "GP" ("cost of OSHC for stomach pain"). Retrieval now searches with the rewrite plus the original words, and the model sees both.
35. **Consistent streaming.** If the streamed answer is later turned into the helpful "I don't know", or a figure is corrected, the UI gets a `replace` event with a reason (`not_in_documents` or `figure`), so what the student finally sees always matches the result.
36. **Mismatch warning.** If a student selects Bupa but asks "does Medibank cover...", the answer carries a note saying which insurer's documents were used (user story 3).

## 10. Tests

```bash
python -m pytest tests -q
```

The 46 tests use a small fictional PDF corpus that is generated on the fly, the tf-idf embedder and a fake LLM, so they run without Ollama. They cover:
- page labels, header stripping, and zero leakage when filtered, for every retriever;
- table rows, query expansion, citation parsing and the grounded flag;
- provider detection and mismatch notes;
- neighbour context, adjustable settings, and compatibility with `pipeline_adapter`;
- number verification, duplicate removal, the context cap, streaming events, follow-up questions and the web API;
- the recommendation guard, typo-tolerant insurer names, the Medicare check and the repair step;
- table sentences, citation correction, the comparison view, PDF links, automatic insurer switching and Terminal-command detection;
- footnote-marker removal, and the significance tool (including refusing mock results);
- helpful refusals with verified contact numbers, the missing-figure check, government documents in product mode only, and the grading export;
- retrieval-only mode never calling the LLM;
- cover-level labels, and clean tables replacing their scrambled page text.
