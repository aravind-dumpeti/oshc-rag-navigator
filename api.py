"""
api.py - web API for the OSHC Navigator frontend.

OWNER: Pipeline (Aravind Dumpeti). Wraps rag_pipeline so any frontend
(React, plain HTML, Streamlit) can use it over HTTP.

Run:
    uvicorn api:app --port 8000
Then open http://localhost:8000/docs to try every endpoint in the browser.

Endpoints:
    GET  /health            is it up, which models, is the index loaded
    GET  /providers         ["allianz", "bupa", "medibank"] with display names
    POST /ask               full answer as JSON (simplest to use)
    POST /compare           the same question answered separately for every insurer
    GET  /documents/{provider}/{file}   the policy PDF itself - every source has a
                            "url" like /documents/bupa/brochure.pdf#page=3 that opens
                            the PDF at the cited page
    GET  /evaluation        evaluation results (results/metrics.csv etc.) for the Test results tab
    POST /ask/stream        the same, streamed as Server-Sent Events: the sources
                            arrive first, then the answer word by word, then the
                            final result - the UI can show text within ~2 s

Request body for /ask and /ask/stream:
    {"question": "Is ambulance covered?",
     "provider": "bupa",                 # or null for all insurers
     "history": [{"role": "user", "content": "..."},
                 {"role": "assistant", "content": "..."}]}   # optional, for follow-ups
"""

import csv
import json
import os
import re
import time
import threading
from urllib.parse import quote
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field

import rag_pipeline as rp

_state = {"warm": False, "warmup_s": None, "error": None}


def _warm():
    try:
        _state["warmup_s"] = rp.warmup()
        _state["warm"] = True
    except BaseException as e:            # SystemExit from a missing index/Ollama too
        _state["error"] = str(e)


@asynccontextmanager
async def lifespan(_app):
    # load models in the background so the server starts instantly
    threading.Thread(target=_warm, daemon=True).start()
    yield


app = FastAPI(title="OSHC Navigator API", version="2.0", lifespan=lifespan,
              description="Answers questions about Overseas Student Health Cover from the "
                          "student's own insurer's policy documents, with page citations.")

# Allow a frontend served from another port (e.g. React on :3000) to call this.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class Turn(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str


class AskRequest(BaseModel):
    # the example is what the /docs page pre-fills, so testers start from a real question
    model_config = {"json_schema_extra": {"examples": [
        {"question": "Is ambulance covered?", "provider": "bupa"}]}}
    question: str = Field(..., min_length=2, max_length=1000)
    provider: Optional[str] = None
    history: List[Turn] = []
    top_k: Optional[int] = Field(None, ge=1, le=15)
    # True = the naive baseline: search every insurer's documents mixed together,
    # no insurer detection, no government docs - used by the "Why it matters" demo
    baseline: bool = False
    # True = answer only from `provider` even if the question names another insurer
    # (used by the side-by-side compare view)
    lock_provider: bool = False


def _kwargs(req: AskRequest) -> dict:
    kw = {}
    if req.history:
        kw["history"] = [t.model_dump() for t in req.history]
    if req.top_k:
        kw["top_k"] = req.top_k
    if req.lock_provider:
        kw["detect_provider"] = False
    return kw


def _retrieved(r):
    """How many retrieved passages came from each insurer - shown in the UI so a
    student can see exactly whose documents an answer was built from."""
    counts = {}
    for c in r.get("chunks") or []:
        counts[c["provider"]] = counts.get(c["provider"], 0) + 1
    r["retrieved"] = counts
    r.pop("chunks", None)            # the UI needs the cited sources, not all retrieved text
    return r


def _add_urls(sources):
    for s in sources or []:
        s["url"] = f"/documents/{s['provider']}/{quote(s['document'])}#page={s['page']}"
    return sources


class CompareRequest(BaseModel):
    model_config = {"json_schema_extra": {"examples": [
        {"question": "What is the waiting period for pre-existing conditions?"}]}}
    question: str = Field(..., min_length=2, max_length=1000)
    providers: Optional[List[str]] = None


WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")


@app.get("/", include_in_schema=False)
def root():
    """The student-facing website (web/index.html); the API docs stay at /docs."""
    page = os.path.join(WEB_DIR, "index.html")
    if os.path.isfile(page):
        return FileResponse(page, media_type="text/html")
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"ok": True, "models_loaded": _state["warm"], "warmup_seconds": _state["warmup_s"],
            "error": _state["error"], "llm_model": rp.SETTINGS["llm_model"],
            "embedder": f"{rp.SETTINGS['embedder']}:{rp.SETTINGS['embed_model'] or rp.EMBED_DEFAULTS[rp.SETTINGS['embedder']]}"}


@app.get("/providers")
def providers():
    try:
        idx = rp.load_index()
        docs, pages = {}, {}
        for c in idx.chunks:
            docs.setdefault(c["provider"], set()).add(c["document"])
            pages.setdefault(c["provider"], set()).add((c["document"], c["page"]))
        return [{"id": p, "name": rp.provider_label(p), "documents": len(docs.get(p, ())),
                 "pages": len(pages.get(p, ())),
                 "shared_documents": sum(len(docs.get(g, ())) for g in rp.SHARED_PROVIDERS)}
                for p in rp.list_providers()]
    except SystemExit as e:
        raise HTTPException(503, str(e))


@app.post("/ask")
def ask(req: AskRequest):
    try:
        if req.baseline:
            r = rp.run_query(req.question, provider=None, detect_provider=False)
        else:
            r = rp.answer(req.question, req.provider, **_kwargs(req))
    except ValueError as e:          # unknown provider
        raise HTTPException(400, str(e))
    except SystemExit as e:          # Ollama not running / no index
        raise HTTPException(503, str(e))
    _retrieved(r)
    _add_urls(r["sources"])
    return r


@app.post("/compare")
def compare(req: CompareRequest):
    try:
        res = rp.compare_providers(req.question, req.providers)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except SystemExit as e:
        raise HTTPException(503, str(e))
    for row in res["rows"]:
        _add_urls(row["sources"])
    return res


@app.get("/documents/{provider}/{filename}")
def document(provider: str, filename: str):
    """Serve a policy PDF so a citation can open it at the right page."""
    root = os.path.realpath(rp.SETTINGS["raw_dir"])
    path = os.path.realpath(os.path.join(root, provider, filename))
    if not path.startswith(root + os.sep) or not os.path.isfile(path) or not path.lower().endswith(".pdf"):
        raise HTTPException(404, "document not found")
    return FileResponse(path, media_type="application/pdf",
                        headers={"Content-Disposition": f"inline; filename=\"{quote(filename)}\""})


HERE = os.path.dirname(os.path.abspath(__file__))


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


@app.get("/evaluation")
def evaluation():
    """The evaluation results (written by evaluate.py and tools/significance.py) for the
    website's "Test results" tab. Nothing here is computed or invented by the API: it
    only reads the files the evaluation wrote, and says so when they don't exist yet."""
    res_dir = os.path.join(HERE, "results")
    out = {"available": False, "updated": None, "mock": False, "modes": [], "questions": [],
           "significance": None, "gold": None}
    gold_path = os.path.join(HERE, "gold_set.csv")
    if os.path.isfile(gold_path):
        with open(gold_path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        cats = {}
        for r in rows:
            cats[r.get("category", "?")] = cats.get(r.get("category", "?"), 0) + 1
        refs = sum(1 for r in rows if (r.get("reference_pages") or r.get("reference_chunk_ids") or "").strip())
        out["gold"] = {"questions": len(rows), "categories": cats, "references_filled": refs,
                       "answerable": sum(1 for r in rows if r.get("category") != "unanswerable")}
    mpath = os.path.join(res_dir, "metrics.csv")
    if not os.path.isfile(mpath):
        return out
    with open(mpath, encoding="utf-8") as f:
        out["modes"] = [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]
    out["available"] = bool(out["modes"])
    out["updated"] = time.strftime("%d %b %Y, %H:%M", time.localtime(os.path.getmtime(mpath)))
    raw = {}
    for label in ("unfiltered", "filtered"):
        p = os.path.join(res_dir, f"raw_{label}.json")
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                raw[label] = {r["qid"]: r for r in json.load(f)}
    # same check as tools/significance.py: the adapter's mock must never pass for real results
    for rows in raw.values():
        for r in rows.values():
            if str(r.get("answer", "")).startswith("[mock") or any(
                    re.fullmatch(r"[a-z]+_p\d{3}_c\d", str(c)) for c in r.get("retrieved_chunk_ids", [])):
                out["mock"] = True
    if "unfiltered" in raw and "filtered" in raw:
        pick = lambda r: {k: r.get(k) for k in ("hit", "page_hit", "refused", "correct_refusal",
                                                  "provider_leak", "retrieved_providers")}
        for qid, b in raw["unfiltered"].items():
            m = raw["filtered"].get(qid)
            if m:
                out["questions"].append({"qid": qid, "question": b.get("question"),
                                         "category": b.get("category"),
                                         "provider": m.get("provider_asked"),
                                         "baseline": pick(b), "ours": pick(m)})
    sp = os.path.join(res_dir, "significance.md")
    if os.path.isfile(sp):
        with open(sp, encoding="utf-8") as f:
            out["significance"] = f.read()
    return out


@app.post("/ask/stream")
def ask_stream(req: AskRequest):
    kw = _kwargs(req)

    def events():
        try:
            for ev in rp.answer_stream(req.question, req.provider, **kw):
                if ev["type"] == "done":
                    _retrieved(ev["result"])
                    _add_urls(ev["result"]["sources"])
                yield f"event: {ev['type']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
        except (ValueError, SystemExit) as e:
            yield f"event: error\ndata: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
