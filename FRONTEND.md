# OSHC Navigator – website

Owner: Aravind Dumpeti (Frontend). File: `web/index.html`, served by `api.py`.

## Run it

```bash
conda activate oshc
python rag_pipeline.py build          # only if documents or the index format changed
uvicorn api:app --port 8000
```

Open **http://localhost:8000**. The developer API docs are still at http://localhost:8000/docs.

The page is plain HTML, CSS and JavaScript: no build step and no extra packages. It talks to the API on the same address, so there are no CORS issues.

## What's on the page

| Part | What it does | API used |
|---|---|---|
| **Welcome screen** (first visit only) | "Which insurer is your OSHC with?" as three cards, plus the three promises (private, grounded, honest). No account: the choice is kept in the browser. Reopen it from the sidebar ("Change insurer / welcome screen"), or add `?welcome` to the address (http://localhost:8000/?welcome) to show it again, e.g. at the start of the video. | `GET /providers` |
| **Sidebar button** (top left) | Hides or shows the sidebar, like the Claude app; remembered. | |
| **Insurer picker** (left) | Allianz Care / Bupa / Medibank, with how many documents and pages each has. Answers come only from that insurer's documents, plus Department of Health rules. The choice is remembered. The coloured pill in the question box also switches insurer. | `GET /providers` |
| **Status pill** (top right) | Green "Ready" once the models are loaded; red if Ollama isn't running. Moon button toggles dark mode. | `GET /health` |
| **Ask**: start screen | Six topic cards (doctor, medicines, emergencies, existing conditions, pregnancy, claiming). One click asks a real question. | |
| **Ask**: live pipeline trace | While answering, four steps light up: question understood, passages found *in your insurer only*, answer written, figures checked. It shows the RAG pipeline working live, which is useful in the video. | `POST /ask/stream` |
| **Ask**: answer card | The direct answer in bold, numbered citation chips, source cards (insurer, cover level, page, section), trust badges, time taken. Hovering a chip highlights its source card. | (same) |
| **Evidence drawer** | Click any chip or source card: a panel slides in with the exact passage the answer used, with the figures from the answer highlighted in yellow, and a tab showing the original PDF page. | `/documents/...` |
| **Ask**: after each answer | Copy (answer and sources), "Compare across insurers" (sends the question to Compare), 👍/👎, and two suggested follow-up questions. Voice input 🎤 in Chrome/Safari. | |
| "I don't know" card | When the documents don't answer, it says so and shows a tap-to-call button with the insurer's number and the page it came from. | (same) |
| **Compare** tab | One question; each insurer's column fills in as soon as it's ready, with the **key figure** in large type. A banner says whether the insurers agree or differ. We never say which is "best". | `POST /ask` with `lock_provider: true`, once per insurer |
| **Why it matters** tab | Generic chatbot (all insurers mixed) vs OSHC Navigator. A coloured bar shows **whose documents each one read**, e.g. "4 of 5 passages from other insurers", plus a warning when the generic answer quotes another insurer. | `POST /ask` with `baseline: true`, then with your insurer |
| **Test results** tab | The evaluation as a dashboard: the headline "wrong-insurer documents" rate (generic vs ours), every metric as paired bars with the change, the McNemar significance tables, and every test question with a **Try it ▸** button that replays it in *Why it matters*. It only reads `results/metrics.csv`, `results/raw_*.json` and `results/significance.md`, so it shows real numbers or says there are none yet (and flags mock results). Metrics that need reference pages say "pending" until `gold_set.csv` has them. | `GET /evaluation` |
| **This session** card | Questions answered, % of answers with every figure verified, pages cited, average answer time. | |
| **Download feedback** (footer) | 👍/👎 ratings saved in the browser, exported as a CSV for the user test. | |

It works on phones (single column), follows the system's dark mode, and respects "reduce motion".

## Demo script for the video (about 60 seconds)

0. Open **http://localhost:8000/?welcome**: the welcome screen, pick **Allianz Care**, then **Start**. That's the opening shot.
1. **Why it matters** tab, insurer **Allianz Care**, question "How long is the waiting period for pre-existing conditions?" → **Run both**. Point at the bar ("N of 5 passages from other insurers") and the red warning on the left, then the Allianz-only answer on the right.
2. **Ask** tab: click the 💊 Medicines card → point at the live trace steps → click a citation chip → the drawer shows the exact passage with the figure highlighted → "Original PDF page" tab.
3. Ask something the policy doesn't cover ("Can I use OSHC for a gym membership?") → the honest "not in your documents" card with the phone number.
4. **Test results** tab: the big "X% → 0%" number is the project's headline finding; click **Try it ▸** on a leaked question to replay it live.
5. **Compare insurers**: "What is the waiting period for pre-existing conditions?" → three different answers side by side.

Record the screen with QuickTime (File → New Screen Recording). Answers take about 5–20 seconds on the laptop, so trim the waits in editing, or ask each question once beforehand: repeat questions come from the cache instantly.

## For the user test (5 students)

Give each student 3 tasks, for example "find out if you can claim for a GP visit and how much". Time them with the website, and with the insurer's PDF alone. Ask them to rate each answer with 👍/👎, then use **Download feedback** in the footer to get the CSV. Also ask them to rate usefulness and clarity from 1 to 5. The comparison is your "value to stakeholders" evidence.
