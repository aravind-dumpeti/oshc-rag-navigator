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
    POST /ask/stream        the same, streamed as Server-Sent Events: the sources
                            arrive first, then the answer word by word, then the
                            final result - the UI can show text within ~2 s

Request body for /ask and /ask/stream:
    {"question": "Is ambulance covered?",
     "provider": "bupa",                 # or null for all insurers
     "history": [{"role": "user", "content": "..."},
                 {"role": "assistant", "content": "..."}]}   # optional, for follow-ups
"""

import json
import os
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
    question: str = Field(..., min_length=2, max_length=1000)
    provider: Optional[str] = None
    history: List[Turn] = []
    top_k: Optional[int] = Field(None, ge=1, le=15)


def _kwargs(req: AskRequest) -> dict:
    kw = {}
    if req.history:
        kw["history"] = [t.model_dump() for t in req.history]
    if req.top_k:
        kw["top_k"] = req.top_k
    return kw


def _add_urls(sources):
    for s in sources or []:
        s["url"] = f"/documents/{s['provider']}/{quote(s['document'])}#page={s['page']}"
    return sources


class CompareRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    providers: Optional[List[str]] = None


@app.get("/", include_in_schema=False)
def root():
    # until the frontend is served here, the bare address opens the interactive API docs
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"ok": True, "models_loaded": _state["warm"], "warmup_seconds": _state["warmup_s"],
            "error": _state["error"], "llm_model": rp.SETTINGS["llm_model"],
            "embedder": f"{rp.SETTINGS['embedder']}:{rp.SETTINGS['embed_model'] or rp.EMBED_DEFAULTS[rp.SETTINGS['embedder']]}"}


@app.get("/providers")
def providers():
    try:
        return [{"id": p, "name": rp.provider_label(p)} for p in rp.list_providers()]
    except SystemExit as e:
        raise HTTPException(503, str(e))


@app.post("/ask")
def ask(req: AskRequest):
    try:
        r = rp.answer(req.question, req.provider, **_kwargs(req))
    except ValueError as e:          # unknown provider
        raise HTTPException(400, str(e))
    except SystemExit as e:          # Ollama not running / no index
        raise HTTPException(503, str(e))
    r.pop("chunks", None)            # the UI needs the cited sources, not all retrieved text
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


@app.post("/ask/stream")
def ask_stream(req: AskRequest):
    kw = _kwargs(req)

    def events():
        try:
            for ev in rp.answer_stream(req.question, req.provider, **kw):
                if ev["type"] == "done":
                    ev["result"].pop("chunks", None)
                    _add_urls(ev["result"]["sources"])
                yield f"event: {ev['type']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
        except (ValueError, SystemExit) as e:
            yield f"event: error\ndata: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
