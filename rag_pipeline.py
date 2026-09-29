"""
rag_pipeline.py - the OSHC Navigator retrieval + generation engine.

OWNER: Pipeline (Aravind Dumpeti).

One function does the job the rest of the team depends on:

    run_query(question, provider=None, top_k=5)  ->  dict
        provider=None      -> baseline: search every insurer's documents
        provider="bupa"    -> our intervention: search only Bupa's documents

Pipeline, in order:
  1. ingest    data/raw/<provider>/*.pdf|.txt|.md  (or pre-labelled data/chunks/*.jsonl)
               column-aware PDF reading; tables extracted separately, row by row
  2. clean     strip repeated headers/footers, page numbers, contents pages, hyphenation
  3. chunk     ~CHUNK_SIZE characters, never crossing a page; each chunk remembers
               the section heading it sits under
  4. index     dense embeddings (Ollama nomic-embed-text by default) + BM25 keywords.
               What gets embedded is "insurer | section | text", so a chunk that
               just says "12 months" still carries what it is about
  5. search    student wording is expanded with policy terms ("script" -> prescription),
               provider filter applied BEFORE ranking, dense + BM25 fused (RRF),
               optional cross-encoder re-ranking
  6. answer    Ollama llama3.2 at temperature 0: answer only from the passages,
               cite them, otherwise reply with the refusal line
  7. check     citations are parsed; an answer that cites nothing is flagged
               as not grounded

Every tunable number lives in SETTINGS and can be overridden without editing this file:
  * environment variable   OSHC_TOP_K=3 python evaluate.py
  * function argument      run_query(q, provider="bupa", top_k=3, chunk_size=800, retriever="dense")
  * CLI flag               python rag_pipeline.py ask "..." --top-k 3 --retriever bm25

CLI:
  python rag_pipeline.py build [--chunk-size 300,500,800]
  python rag_pipeline.py stats
  python rag_pipeline.py ask "question" --provider bupa
  python rag_pipeline.py compare "question" --provider bupa     filtered vs unfiltered
  python rag_pipeline.py chat --provider medibank
  python rag_pipeline.py find "waiting period" --provider bupa  helps annotate gold_set.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# Bump when chunk content changes, so old indexes are not silently reused.
PIPELINE_VERSION = "v6"


# ==========================================================================
# SETTINGS - the only place numbers live. Evaluation may override any of them.
# ==========================================================================

def _env(name, default, cast=str):
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    if cast is bool:
        return v.strip().lower() in ("1", "true", "yes", "on")
    return cast(v)


SETTINGS = {
    # --- chunking --------------------------------------------------------
    "chunk_size":      _env("OSHC_CHUNK_SIZE", 500, int),     # characters
    "chunk_overlap":   _env("OSHC_CHUNK_OVERLAP", 50, int),   # characters
    "min_chunk_chars": _env("OSHC_MIN_CHUNK", 40, int),       # drop tiny fragments
    "tables":          _env("OSHC_TABLES", True, bool),       # extract tables row by row

    # --- retrieval -------------------------------------------------------
    "top_k":           _env("OSHC_TOP_K", 5, int),
    "retriever":       _env("OSHC_RETRIEVER", "hybrid"),      # hybrid | dense | bm25
    "rrf_k":           _env("OSHC_RRF_K", 60, int),           # reciprocal rank fusion constant
    "expand_query":    _env("OSHC_EXPAND_QUERY", True, bool), # student words -> policy words
    "rewrite_query":   _env("OSHC_REWRITE_QUERY", False, bool),  # LLM rewrites the question first
    "reranker":        _env("OSHC_RERANKER", "none"),         # none | cross-encoder
    "rerank_model":    _env("OSHC_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
    "rerank_pool":     _env("OSHC_RERANK_POOL", 20, int),     # candidates given to the re-ranker
    # Refuse without calling the LLM when the best chunk's dense similarity is
    # below this. 0 = off. Tune on the unanswerable questions (see PIPELINE.md).
    "min_score":       _env("OSHC_MIN_SCORE", 0.0, float),
    # Give the LLM the chunk that follows each retrieved chunk as well, so a
    # footnote or "except..." clause that spilled over is not lost. 0 = off.
    "neighbors":       _env("OSHC_NEIGHBORS", 1, int),
    # Cap on passage text sent to the LLM. Less text = faster answers on a laptop.
    "max_context_chars": _env("OSHC_MAX_CONTEXT", 6000, int),
    # Drop a retrieved chunk that is a near-copy (cosine >= this) of a better one.
    # Insurers repeat the same table in several PDFs; duplicates waste the top-k. 0 = off.
    "dedupe":          _env("OSHC_DEDUPE", 0.95, float),
    # When filtering, also allow provider-neutral documents (folder "government").
    "include_shared":  _env("OSHC_INCLUDE_SHARED", False, bool),
    # Frontend helper answer() reads "Bupa" in the question as the provider.
    "detect_provider": _env("OSHC_DETECT_PROVIDER", False, bool),
    # "Which insurer is best / cheapest / should I choose?" is answered with a fixed,
    # honest reply instead of the LLM - the documents cannot support a recommendation.
    "guard_recommendations": _env("OSHC_GUARD_RECOMMENDATIONS", True, bool),
    # If an answer states a figure that is not in its sources, ask the LLM once to fix it.
    "repair": _env("OSHC_REPAIR", True, bool),
    # An answer with no citation, or with a figure its sources don't contain, is
    # replaced by the "not in your documents" reply (after repair has been tried).
    "strict_grounding": _env("OSHC_STRICT_GROUNDING", True, bool),

    # --- models ----------------------------------------------------------
    "embedder":        _env("OSHC_EMBEDDER", "ollama"),       # ollama | st | tfidf
    "embed_model":     _env("OSHC_EMBED_MODEL", ""),          # blank = embedder default
    "llm":             _env("OSHC_LLM", "ollama"),            # ollama | none
    "llm_model":       _env("OSHC_LLM_MODEL", "llama3.2"),
    "temperature":     _env("OSHC_TEMPERATURE", 0.0, float),
    "num_ctx":         _env("OSHC_NUM_CTX", 4096, int),
    "max_answer_tokens": _env("OSHC_MAX_ANSWER_TOKENS", 350, int),
    "keep_alive":      _env("OSHC_KEEP_ALIVE", "30m"),        # keep models loaded between questions
    "ollama_host":     _env("OLLAMA_HOST", "http://localhost:11434"),

    # --- paths -----------------------------------------------------------
    "raw_dir":         _env("OSHC_RAW_DIR", os.path.join(HERE, "data", "raw")),
    "chunks_dir":      _env("OSHC_CHUNKS_DIR", os.path.join(HERE, "data", "chunks")),
    "index_dir":       _env("OSHC_INDEX_DIR", os.path.join(HERE, "index")),
    "cache_llm":       _env("OSHC_CACHE_LLM", True, bool),
}

EMBED_DEFAULTS = {
    "ollama": "nomic-embed-text",
    "st": "sentence-transformers/all-MiniLM-L6-v2",
    "tfidf": "tfidf",
}

SHARED_PROVIDERS = {"government"}

PROVIDER_ALIASES = {
    "medibank": "medibank", "medibank private": "medibank", "ahm": "medibank",
    "allianz": "allianz", "allianz care": "allianz", "allianzcare": "allianz",
    "bupa": "bupa",
    "nib": "nib",
    "government": "government", "gov": "government", "department of health": "government",
    "doh": "government", "health": "government", "shared": "government",
}

PROVIDER_LABELS = {
    "medibank": "Medibank", "allianz": "Allianz Care", "bupa": "Bupa",
    "nib": "nib", "government": "Department of Health",
}

# Words a student uses in the question -> the words the policy documents use.
# Written from general OSHC vocabulary. Used to widen the search query only;
# the question shown to the LLM is the student's own.
QUERY_GLOSSARY = {
    r"\bscripts?\b": "prescription medicines pharmaceutical",
    r"\b(chemist|pharmacy|pharmacist)\b": "prescription medicines pharmacy PBS",
    r"\b(medicines?|meds|drugs?|pills?|tablets?)\b": "prescription medicines pharmaceutical benefits",
    r"\b(paramedics?|ambo)\b": "ambulance emergency transport",
    r"\b(ambulance|000)\b": "ambulance emergency transport",
    r"\b(therapist|therapy|counsell?or|counsell?ing|depression|anxiety|mental)\b":
        "psychiatric psychology mental health counselling",
    r"\bpsycholog": "psychologist psychology mental health consultation",
    r"\b(before (i|we) (came|arrived|moved)|back home|already had|existing (illness|condition))\b":
        "pre-existing condition waiting period",
    r"\b(pregnan\w*|baby|give birth|birth|obstetric\w*|maternity)\b": "pregnancy birth obstetrics waiting period",
    r"\b(wait|waiting|how long before|straight away|immediately|right away)\b": "waiting period",
    r"\b(teeth|tooth|dentist|dental|crown|root canal|filling|braces)\b": "dental major dental general dental extras",
    r"\b(glasses|contacts|contact lenses|optometrist)\b": "optical extras",
    r"\b(physio|chiro|osteo|massage)\b": "physiotherapy chiropractic extras",
    r"\b(gp|gps|doctor|doctors)\b": "general practitioner GP consultations out-of-hospital medical services",
    r"\bbulk.?bill\w*\b": "bulk billing MBS fee",
    r"\b(specialist|surgeon)\b": "specialist medical services MBS fee referral",
    r"\b(scan|x-?ray|mri|ultrasound|blood test|pathology)\b": "pathology radiology diagnostic imaging",
    r"\b(emergency department|ed|a&e|hospital)\b": "hospital admission accommodation",
    r"\b(get (my )?money back|reimburs\w*|refund\w*|pay(s)? me back|claim\w*)\b":
        "claim benefit reimburse",
    r"\b(deadline|time limit|how long do i have|too late)\b": "time limit submitting claim within",
    r"\b(how quickly|how long .{0,20}(take|process)|processed?)\b": "process claim working days",
    r"\b(cost|price|pay|out.of.pocket|gap|fee|charge)\b": "benefit amount we pay member contribution gap",
    r"\b(most|maximum|max|cap|limit|per year|a year|yearly|annual)\b": "annual limit yearly limit maximum",
    r"\b(cancel|cancell\w*|stop my policy)\b": "cancellation refund",
    r"\b(partner|wife|husband|spouse|child|kids?|family|dependants?)\b": "dependant couple family membership",
    r"\b(travel|interstate|another state|overseas)\b": "travel Australia-wide",
    r"\b(vaccin\w*|jab|flu shot|covid)\b": "vaccination immunisation",
    r"\b(not urgent|non.?urgent|non.?emergency|take me home)\b":
        "non-emergency transport immediate professional attention not required general patient transportation discharge",
    r"\bexcess\b": "excess co-payment",
    r"\b(repatriat\w*|fly home|sent home)\b": "repatriation",
}

REFUSAL_TEXT = "I don't have that information."

_REFUSAL_MARKERS = [
    "don't have that information", "do not have that information",
    "does not contain", "doesn't contain", "not mentioned in the",
    "no information about", "cannot find", "can't find", "not provided in the",
    "unable to find", "not covered in the provided", "context does not",
    "passages do not", "passages don't",
]


def normalise_provider(p: Optional[str]) -> Optional[str]:
    if p is None:
        return None
    key = re.sub(r"[\s_\-]+", " ", str(p).strip().lower())
    if key in ("", "all", "none", "any", "unfiltered"):
        return None
    return PROVIDER_ALIASES.get(key, key.replace(" ", ""))


def provider_label(p: str) -> str:
    return PROVIDER_LABELS.get(p, p.title())


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# Real words that look like insurer names but are not ("Medicare" is the public system).
_NOT_PROVIDERS = {"medicare", "medical", "medicine", "medicines", "alliance", "balance", "bump"}


def providers_mentioned(question: str) -> List[str]:
    """Insurers named in the question, tolerating small typos ('medibnk', 'alianz')."""
    q = question.lower()
    found = []
    for alias, canon in PROVIDER_ALIASES.items():
        if canon in SHARED_PROVIDERS:
            continue
        if re.search(r"\b" + re.escape(alias) + r"\b", q) and canon not in found:
            found.append(canon)
    for w in re.findall(r"[a-z]{5,}", q):
        if w in _NOT_PROVIDERS:
            continue
        for canon in ("medibank", "allianz"):
            if canon not in found and _edit_distance(w, canon) <= (2 if len(canon) > 7 else 1):
                found.append(canon)
    return found


_RECOMMEND_RE = re.compile(
    r"\b(best|cheapest|cheaper|better|worse|worst|recommend\w*|good value|worth it|"
    r"should i (choose|pick|get|go with|buy|take|switch)|which (one|provider|insurer|company|cover|policy) "
    r"(is|should|would|to)|which (is|would be) (best|better|cheaper|cheapest))\b", re.I)

RECOMMENDATION_REPLY = (
    "I can't recommend an insurer or say which one is best or cheapest. That depends on your "
    "needs and on prices, and these policy documents don't compare insurers. What I can do is "
    "tell you exactly what a policy says, so you can compare them yourself - for example the "
    "waiting period for pre-existing conditions, what you pay for prescription medicines, or "
    "how ambulance cover works. Pick an insurer and ask about the thing that matters to you.")


# Where a student can ask when the documents don't answer. Every number here was
# copied from the insurer's own PDF; contact_for() re-checks that it is still in
# the indexed text of that document before using it, so a stale entry is never shown.
CONTACTS = {
    "allianz": ("13 OSHC (13 67 42)", "13 67 42", "IMP3731 OSHC Standard Policy July 2026.pdf"),
    "bupa": ("1800 888 942", "1800 888 942", "oshc-important-information.pdf"),
    "medibank": ("134 148", "134 148", "Essentials_OSHC_Cover_Summary.pdf"),
}


def contact_for(provider: Optional[str], idx: "Index") -> Optional[dict]:
    if provider not in CONTACTS:
        return None
    shown, needle, doc = CONTACTS[provider]
    squash = lambda t: re.sub(r"\s+", "", t)
    for c in idx.chunks:
        if c["provider"] == provider and c["document"] == doc and squash(needle) in squash(c["text"]):
            return {"provider": provider, "phone": shown, "document": doc, "page": int(c["page"])}
    return None


def helpful_refusal(provider: Optional[str], idx: "Index") -> Tuple[str, Optional[dict]]:
    """'I don't know' plus a next step, still grounded in the insurer's own document."""
    if not provider:
        return REFUSAL_TEXT, None
    name = provider_label(provider)
    c = contact_for(provider, idx)
    text = f"I don't have that information in {name}'s policy documents."
    if c:
        text += f" You can ask {name} directly on {c['phone']} ({c['document']}, page {c['page']})."
    return text, c


_QUANTITY_Q_RE = re.compile(
    r"\b(how (much|many|long|soon|quickly|often)|deadline|time limit|maximum|minimum|the most|"
    r"limit|cost|price|percentage|what share)\b", re.I)

WAITING_REPAIR_PROMPT = """Your answer starts with a plain "No", but the passages say this can't be claimed only while a waiting period applies. Rewrite the answer so that the first sentence says it can be claimed after the waiting period, then give how long the waiting period is and when it starts, with [n] citations. Keep any other conditions. Reply with the corrected answer only."""

# "No, you can't claim for X" when the policy only says "not during the waiting period".
_FLAT_NO_RE = re.compile(r"^\W*(no\b|you (cannot|can not|can't)\b|(it|this|that) (is|isn't|is not) not covered)", re.I)
_WAIT_Q_RE = re.compile(r"\b(wait|waiting)\b", re.I)
_WAIT_RULE_RE = re.compile(r"(while|during) (a|the|any) waiting period|waiting period[^.]{0,80}pre-existing|"
                           r"pre-existing[^.]{0,120}waiting period", re.I)


WAITING_ADD_PROMPT = """The passages say a waiting period applies to pre-existing conditions, but your answer doesn't mention it. Rewrite the answer so the first sentence says the condition can be claimed after the waiting period, then give how long the waiting period is and when it starts, with [n] citations. Reply with the corrected answer only."""

_PREEXISTING_Q_RE = re.compile(r"pre-?existing|before (i|we) (came|arrived|moved|got here)|back home|already had|"
                               r"had .{0,40} before|existing (illness|condition)", re.I)


def missing_waiting_period(question: str, answer: str, evidence: List[str]) -> bool:
    """The other half of the waiting-period problem: "Yes, you can claim for asthma"
    with no word about the 12-month wait the policy puts on pre-existing conditions."""
    return (bool(_PREEXISTING_Q_RE.search(question)) and not re.search(r"\bwait", answer, re.I)
            and any(_WAIT_RULE_RE.search(t) for t in evidence))


def needs_waiting_repair(question: str, answer: str, evidence: List[str]) -> bool:
    """A waiting period delays cover; it doesn't remove it. True when the answer opens
    with a flat "No" to a can-I-claim question although its sources only rule the
    claim out during a waiting period. Questions that ask about waiting itself
    ("Do I have to wait...?") are left alone - "No" is a fine answer there."""
    return (bool(_FLAT_NO_RE.match(answer)) and not _WAIT_Q_RE.search(question)
            and any(_WAIT_RULE_RE.search(t) for t in evidence))


# Words too general to show the passages are about the thing asked.
_GENERIC_Q_WORDS = set("""claim claims claimed cover covered covers coverage oshc policy insurance insurer use using
pay paid get australia australian student students treatment need does include includes card bupa medibank
allianz nib health help want anything money back able allowed came come going take takes make""".split())


def question_terms(question: str) -> List[str]:
    _tokens("")                                     # loads the stop-word list
    return [w for w in re.findall(r"[a-z][a-z'-]+", question.lower())
            if len(w) >= 3 and w not in (_STOP or ()) and w not in _GENERIC_Q_WORDS]


def unsupported_no(question: str, answer: str, evidence: List[str]) -> bool:
    """True when the answer is a flat "No" about something its cited passages never
    mention ("Does my cover include veterinary treatment?" -> "No [1]" citing
    passages with no word about vets or pets). A "No" the documents don't state is
    a guess, so it becomes the helpful "not in your documents" reply instead."""
    if not _FLAT_NO_RE.match(answer):
        return False
    terms = question_terms(question)
    text = " ".join(evidence).lower()
    return bool(terms) and not any(t[:5] in text for t in terms)


MISSING_FIGURE_PROMPT = """The question asks for an amount, a time period or a limit, but your answer does not state one. Give it exactly as written in the passages, with its [n] citation. If the passages do not give it, say so. Reply with the corrected answer only."""


def is_recommendation_request(question: str) -> bool:
    return bool(_RECOMMEND_RE.search(question))


# Chat that isn't a policy question ("thanks", "are you sure?", "you have enough info
# right"). Without this, the follow-up rewriter turns it into an invented question
# and the model answers something the student never asked.
_SMALL_TALK_RE = re.compile(
    r"^\s*(hi|hello|hey|thanks?( you)?|thank you|thx|cheers|ok(ay)?|cool|great|nice|perfect|got it|"
    r"bye|goodbye|are you sure|you sure|really|is that (right|correct|true)|"
    r"(do )?you (have|got) enough (info|information|data|details)|who are you|what can you do|"
    r"what are you|how do you work)[\s,!.?]*(right|mate|then|thanks)?[\s!.?]*$", re.I)

SMALL_TALK_REPLY = (
    "I'm OSHC Navigator. I answer questions about your Overseas Student Health Cover using only "
    "your insurer's policy documents, and every answer shows the page it came from - click a "
    "number like [1] to read the exact passage and check it yourself. If the documents don't "
    "cover something, I'll say so rather than guess. What would you like to know about your cover?")


def is_small_talk(question: str) -> bool:
    return len(question) <= 60 and bool(_SMALL_TALK_RE.match(question))


# Sentences the model sometimes adds about its own process instead of answering.
_META_RE = re.compile(
    r"^\s*((you|i) have enough information( to answer( (the|this|your) question)?)?[^.]*\.\s*|"
    r"(based on|according to|from) the (provided |given )?passages,?\s*)", re.I)


_BARE_LEAD_RE = re.compile(r"^\W*(yes|no)\s*((?:\[\d+\]\s*)*)[.!]\s+(?=\S)", re.I)


def soften_bare_lead(text: str) -> str:
    """"Yes [1]. If your policy is 2 years or longer, no waiting; if it is shorter,
    12 months." A bare Yes/No in front of an answer that depends on a condition
    is misleading - the student stops reading at "Yes". Such a lead becomes
    "It depends [1]." The citations are kept; nothing else is changed."""
    m = _BARE_LEAD_RE.match(text)
    if not m:
        return text
    rest = text[m.end():]
    if len(re.findall(r"\bif\b", rest, re.I)) < 2 and not re.search(r"\bif\b.*\b(otherwise|shorter|longer|less than|more than)\b", rest, re.I):
        return text
    cites = m.group(2).strip()
    return f"It depends{(' ' + cites) if cites else ''}. " + rest


_INLINE_REF_RE = re.compile(
    r"\s*(?:,?\s*(?:which is |as stated |as mentioned )?(?:on|in|at) page \d+ of (?:the )?[\"'“][^\"'”]{3,80}\.pdf[\"'”](?: document)?"
    r"(?:,? under the (?:section|heading) [\"'“][^\"'”]{1,60}[\"'”])?)", re.I)


def strip_inline_refs(text: str) -> str:
    """'...on page 1 of the "oshc-important-information.pdf" document, under the section
    "Overseas Student".' The model's own page reference can be wrong; the [n]
    citation (checked against the passage) is what the student should rely on."""
    return _INLINE_REF_RE.sub("", text)


def strip_meta(text: str) -> str:
    out = _META_RE.sub("", text, count=1)
    return (out[:1].upper() + out[1:]) if out and out != text else text


# ==========================================================================
# 1. Ingest: column-aware text + tables
# ==========================================================================

def _slug(s: str) -> str:
    s = os.path.splitext(os.path.basename(s))[0].lower()
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")[:40] or "doc"


def _column_bounds(words, page_width: float, min_gap: float = 8.0) -> List[Tuple[float, float]]:
    """Find vertical gutters (x-ranges almost no word touches) and return the
    column x-ranges between them. Insurer brochures use 2-4 columns; reading
    straight across them interleaves unrelated sentences."""
    if len(words) < 40:
        return [(0, page_width)]
    W = int(page_width) + 2
    cov = np.zeros(W, dtype=int)
    for w in words:
        cov[max(0, int(w["x0"])): min(W, int(w["x1"]) + 1)] += 1
    left = int(min(w["x0"] for w in words))
    right = int(max(w["x1"] for w in words))
    tol = max(2, int(0.01 * len(words)))   # a few headings may span a gutter
    gaps, start = [], None
    for x in range(left, right + 1):
        if cov[x] <= tol:
            start = x if start is None else start
        else:
            if start is not None and x - start >= min_gap:
                gaps.append((start, x))
            start = None
    if not gaps:
        return [(0, page_width)]
    cols, prev = [], 0.0
    for g0, g1 in gaps:
        mid = (g0 + g1) / 2
        cols.append((prev, mid))
        prev = mid
    cols.append((prev, page_width))
    merged = []
    for c in cols:
        if merged and (c[1] - c[0]) < 0.08 * page_width:
            merged[-1] = (merged[-1][0], c[1])
        else:
            merged.append(c)
    if len(merged) > 1 and (merged[0][1] - merged[0][0]) < 0.08 * page_width:
        merged[1] = (merged[0][0], merged[1][1])
        merged.pop(0)
    return merged


_TICKS = {"P": "Included", "✔": "Included", "✓": "Included", "Y": "Included",
          "✘": "Not included", "✗": "Not included", "X": "Not included", "O": "Not included"}


def table_to_lines(table: List[List[Optional[str]]]) -> Tuple[str, List[str]]:
    """Turn a table into (title, ["Row label - Column: value; ...", ...]).
    Row-by-row sentences keep each value next to what it means, which plain
    text extraction loses ("Major dental ... 12 months" ends up lines apart)."""
    rows = [[strip_footnote_markers(re.sub(r"\s+", " ", (c or "")).strip()) for c in r] for r in table]
    rows = [r for r in rows if any(r)]
    if len(rows) < 2:
        return "", []
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    keep = [j for j in range(ncol) if any(r[j] for r in rows)]
    rows = [[r[j] for j in keep] for r in rows]
    if len(keep) < 2:
        return "", []   # one-column "tables" are text boxes, already in the page text
    rows = [[_TICKS.get(c, c) for c in r] for r in rows]

    header = rows[0]
    title = " | ".join(h for h in header if h)
    if len(title) > 160:
        title = title[:157].rsplit(" ", 1)[0] + "..."
    # A header with a single title ("Waiting periods") means the columns are
    # label/value pairs: repeat the title on every row so each line stands alone.
    single_title = sum(1 for h in header if h) == 1
    lines, label = [], ""
    for r in rows[1:]:
        if r[0]:
            label = r[0]
        vals = [r[j] for j in range(1, len(r)) if r[j]]
        if single_title and label and vals:
            if _QUANTITY_RE.fullmatch(label) and not _QUANTITY_RE.fullmatch(vals[0]):
                # "None | GP consultations" -> "Waiting periods: None for GP consultations"
                lines.append(f"{title}: {label} for " + "; ".join(vals))
            else:
                lines.append(f"{title}: {label} - " + "; ".join(vals))
            continue
        vals = []
        for j in range(1, len(r)):
            if not r[j]:
                continue
            h = _short_header(header[j]) if j < len(header) else ""
            vals.append(f"{h}: {r[j]}" if h and h != r[j] else r[j])
        if vals:
            lines.append(f"{label} - " + "; ".join(vals) if label else "; ".join(vals))
        elif r[0]:
            lines.append(r[0])
    return title, lines


def _short_header(h: str, limit: int = 40) -> str:
    """Column labels are repeated on every row, so keep them short:
    'Waiting period (before you can receive benefits)' -> 'Waiting period'."""
    h = re.sub(r"\s*\([^)]*\)", "", h).strip()
    if len(h) > limit:
        h = h[:limit].rsplit(" ", 1)[0]
    return h


_QUANTITY_RE = re.compile(
    r"(none|nil|no|yes|included|not included|unlimited|n/?a|\$\s?[\d,.]+.*|[\d.,]+\s?%.*|"
    r"\d+\s*(day|week|month|year)s?.*|\d[\d,.]*)", re.I)


def _read_pdf(path: str, tables: bool = True) -> List[Tuple[str, List[Tuple[str, List[str]]]]]:
    """Returns one (page_text, [(table_title, table_lines), ...]) per page."""
    try:
        import pdfplumber
    except ImportError:
        from pypdf import PdfReader
        return [((pg.extract_text() or ""), []) for pg in PdfReader(path).pages]
    out = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            # Tables first. A table that converts cleanly into row sentences is
            # removed from the page text: its text version interleaves cells
            # ("100% of the Medicare provided by most General Benefits Schedule
            # Fee"), and a model shown both versions can pick the scrambled one.
            tabs, boxes = [], []
            if tables:
                try:
                    for tb in page.find_tables():
                        title, lines = table_to_lines(tb.extract())
                        if lines:
                            tabs.append((title, lines))
                            boxes.append(tb.bbox)
                except Exception:
                    pass
            pg = page
            if boxes:
                def outside(o, boxes=boxes):
                    if o.get("object_type") != "char":
                        return True
                    cx, cy = (o["x0"] + o["x1"]) / 2, (o["top"] + o["bottom"]) / 2
                    return not any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes)
                pg = page.filter(outside)
            words = pg.extract_words(return_chars=True)
            cols = _column_bounds(words, float(pg.width))
            if len(cols) == 1:
                text = pg.extract_text() or ""
            else:
                # assign whole words to a column (by where the word starts), so a
                # word that crosses a gutter is never cut in half
                starts = [c[0] for c in cols]

                def col_of(x):
                    j = 0
                    while j + 1 < len(starts) and x >= starts[j + 1]:
                        j += 1
                    return j
                owner = {}
                for w in words:
                    j = col_of(w["x0"] + 0.5)
                    for ch in w.get("chars", []):
                        owner[(round(ch["x0"], 2), round(ch["top"], 2))] = j
                parts = []
                for j in range(len(cols)):
                    sub = pg.filter(lambda o, j=j: o.get("object_type") != "char" or
                                    owner.get((round(o["x0"], 2), round(o["top"], 2)),
                                              col_of(o["x0"] + 0.5)) == j)
                    parts.append(sub.extract_text() or "")
                text = "\n\n".join(p for p in parts if p.strip())
            out.append((text, tabs))
    return out


def _read_pdf_pages(path: str) -> List[str]:
    """Text only (kept for backwards compatibility)."""
    return [t for t, _ in _read_pdf(path, tables=False)]


def _read_text_pages(path: str) -> List[str]:
    """Plain text: a form-feed (\\f) or a line '=== page N ===' starts a new page."""
    with open(path, encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    parts = re.split(r"\f|^\s*=+\s*page\s+\d+\s*=+\s*$", raw, flags=re.I | re.M)
    return parts or [raw]


# ==========================================================================
# 2. Clean
# ==========================================================================

_PAGE_NUM_RE = re.compile(r"^\s*(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?\s*$", re.I)
HEADING_MARK = "§§ "


def _norm_line(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def _is_contents_page(lines: List[str]) -> bool:
    head = " ".join(lines[:6]).lower().replace("’", "'")
    if not any(k in head for k in ("contents", "what's inside", "in this guide")):
        return False
    body = [l.strip() for l in lines if l.strip()]
    if not body:
        return False
    numeric = sum(1 for l in body if re.fullmatch(r"\d{1,3}", l) or re.search(r"\.{3,}\s*\d+$|\s\d{1,3}$", l))
    short = sum(1 for l in body if len(l) < 45)
    return short / len(body) > 0.7 and numeric >= 5


_HEADING_STOP = re.compile(r"[.,;:!]$|^[-•*●▪(\d$%]|\bpage\b", re.I)


def _is_heading(line: str, nxt: str) -> bool:
    """Short title-like line followed by more text: 'Waiting periods', 'Making a claim'."""
    s = line.strip()
    if not (3 <= len(s) <= 70) or not nxt.strip():
        return False
    if _HEADING_STOP.search(s) or not re.search(r"[A-Za-z]{3}", s):
        return False
    words = s.split()
    if len(words) > 9 or not s[0].isupper():
        return False
    # a heading usually isn't a sentence that just wrapped: next line starts a new thought
    return nxt.strip()[0].isupper() or nxt.strip()[0] in "•-●▪"


def clean_pages(pages: List[str]) -> List[str]:
    """Remove headers/footers that repeat across pages, bare page numbers,
    contents pages and hyphenation; mark section headings with HEADING_MARK."""
    n = len(pages)
    split = [p.splitlines() for p in pages]

    repeated = set()
    if n >= 3:
        counts = Counter()
        for lines in split:
            edge = [l for l in lines[:3] + lines[-3:] if l.strip()]
            counts.update({_norm_line(l) for l in edge})
        repeated = {k for k, c in counts.items() if c >= max(3, 0.5 * n) and len(k) < 120}

    out = []
    for lines in split:
        if _is_contents_page(lines):
            out.append("")      # table of contents: all headings, no answers
            continue
        kept = []
        for i, line in enumerate(lines):
            s = line.strip()
            if not s:
                kept.append("")
                continue
            near_edge = i < 3 or i >= len(lines) - 3
            if near_edge and _norm_line(s) in repeated:
                continue
            if _PAGE_NUM_RE.match(s):
                continue
            nxt = next((l for l in lines[i + 1:] if l.strip()), "")
            if _is_heading(s, nxt):
                kept += ["", HEADING_MARK + s, ""]
            else:
                kept.append(s)
        text = "\n".join(kept)
        text = strip_footnote_markers(text)
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"(?<![.:;!?\n])\n(?!\n|[-•*●▪]|\d+[.)]|" + re.escape(HEADING_MARK) + ")", " ", text)
        out.append(text.strip())
    return out


# Footnote markers glued to words: "2 months1", "(obstetrics)2", "(MBS)2 fee".
# Needs 3+ lowercase letters or ")" before the digit, so codes like "Group A1" survive.
_FOOTNOTE_RE = re.compile(r"(?:(?<=[a-z]{3})|(?<=\)))\d(?=[\s.,;:)]|$)")


def strip_footnote_markers(text: str) -> str:
    return _FOOTNOTE_RE.sub("", text)


def _strip_marks(text: str) -> str:
    return text.replace(HEADING_MARK, "")


# ==========================================================================
# 3. Chunk
# ==========================================================================

def _split_units(text: str) -> List[str]:
    units = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if para.startswith(HEADING_MARK):
            units.append(para)
            continue
        units.extend(s.strip() for s in re.split(r"(?<=[.!?;:])\s+(?=[A-Z0-9•\-(])|\n", para) if s.strip())
    return units


def chunk_page(text: str, size: int, overlap: int,
               section: str = "") -> Tuple[List[Tuple[str, str]], str]:
    """Pack sentences into ~size-char chunks with ~overlap chars carried over.
    Returns ([(section, chunk_text), ...], section_at_end_of_page).
    A new section heading starts a new chunk once the current one is at least
    a third full, so chunks tend to hold one topic."""
    units = []
    for u in _split_units(text):
        if not u.startswith(HEADING_MARK) and len(u) > size:
            step = max(1, size - overlap)
            units.extend(u[i:i + size] for i in range(0, len(u), step))
        else:
            units.append(u)

    chunks: List[Tuple[str, str]] = []
    cur: List[str] = []
    cur_len = 0
    cur_section = section

    def flush(carry: bool):
        nonlocal cur, cur_len
        chunks.append((cur_section, " ".join(cur)))
        tail, tail_len = [], 0
        if carry:
            for prev in reversed(cur):
                if tail_len + len(prev) > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev) + 1
        cur, cur_len = tail, tail_len

    for u in units:
        if u.startswith(HEADING_MARK):
            heading = u[len(HEADING_MARK):].strip()
            if cur and cur_len >= size / 3:
                flush(carry=False)
            if not cur:
                cur_section = heading
            section = heading
            u = heading
        if cur and cur_len + len(u) + 1 > size:
            flush(carry=True)
            cur_section = section
        if not cur:
            cur_section = section
        cur.append(u)
        cur_len += len(u) + 1
    if cur:
        chunks.append((cur_section, " ".join(cur)))
    return [(s, c.strip()) for s, c in chunks if c.strip()], section


def _iter_raw_documents(raw_dir: str):
    if not os.path.isdir(raw_dir):
        return
    for prov_dir in sorted(os.listdir(raw_dir)):
        full = os.path.join(raw_dir, prov_dir)
        if not os.path.isdir(full) or prov_dir.startswith("."):
            continue
        provider = normalise_provider(prov_dir)
        for fn in sorted(os.listdir(full)):
            if fn.lower().endswith((".pdf", ".txt", ".md")) and not fn.startswith("."):
                yield provider, os.path.join(full, fn)


def _load_prechunked(chunks_dir: str) -> List[dict]:
    """Person 1's labelled chunks: *.jsonl (or .json list / .csv) with at least
    provider, document, page, text. chunk_id and section are optional."""
    rows = []
    if not os.path.isdir(chunks_dir):
        return rows
    for fn in sorted(os.listdir(chunks_dir)):
        path = os.path.join(chunks_dir, fn)
        if fn.endswith(".jsonl"):
            with open(path, encoding="utf-8") as f:
                rows += [json.loads(l) for l in f if l.strip()]
        elif fn.endswith(".json"):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
                rows += data if isinstance(data, list) else data.get("chunks", [])
        elif fn.endswith(".csv"):
            import csv
            with open(path, newline="", encoding="utf-8") as f:
                rows += list(csv.DictReader(f))
    out, seen = [], Counter()
    for r in rows:
        text = str(r.get("text", "")).strip()
        if not text:
            continue
        prov = normalise_provider(r.get("provider"))
        doc = str(r.get("document") or r.get("doc") or r.get("source") or "unknown")
        page = int(float(r.get("page") or r.get("page_number") or 0))
        cid = r.get("chunk_id")
        if not cid:
            base = f"{prov}_{_slug(doc)}_p{page:03d}"
            cid = f"{base}_c{seen[base]:02d}"
            seen[base] += 1
        out.append({"chunk_id": str(cid), "provider": prov, "document": os.path.basename(doc),
                    "page": page, "text": text, "section": str(r.get("section") or ""),
                    "kind": "text"})
    return out


def build_chunks(chunk_size: int, chunk_overlap: int, raw_dir: str = None,
                 chunks_dir: str = None, verbose: bool = True, tables: bool = None) -> List[dict]:
    raw_dir = raw_dir or SETTINGS["raw_dir"]
    chunks_dir = chunks_dir or SETTINGS["chunks_dir"]
    tables = SETTINGS["tables"] if tables is None else tables
    min_chars = SETTINGS["min_chunk_chars"]

    docs = list(_iter_raw_documents(raw_dir))
    if not docs:
        pre = _load_prechunked(chunks_dir)
        if pre:
            if verbose:
                print(f"Using {len(pre)} pre-labelled chunks from {chunks_dir} "
                      f"(chunk_size is fixed by whoever made them)")
            return pre
        raise SystemExit(
            f"No documents found.\n  Put PDFs in {raw_dir}/<provider>/  e.g. data/raw/bupa/bupa_oshc_policy.pdf\n"
            f"  or labelled chunks (.jsonl) in {chunks_dir}/")

    chunks = []
    for provider, path in docs:
        if path.lower().endswith(".pdf"):
            read = _read_pdf(path, tables=tables)
            pages = [t for t, _ in read]
            page_tables = [tb for _, tb in read]
        else:
            pages = _read_text_pages(path)
            page_tables = [[] for _ in pages]
        pages = clean_pages(pages)
        doc = os.path.basename(path)
        slug = _slug(doc)
        n_text = n_tab = 0
        section = ""
        for pno, text in enumerate(pages, start=1):   # PDF page index, 1-based
            page_chunks, section = chunk_page(text, chunk_size, chunk_overlap, section)
            for ci, (sec, ch) in enumerate(page_chunks):
                ch = _strip_marks(ch)
                if len(ch) < min_chars:
                    continue
                chunks.append({
                    "chunk_id": f"{provider}_{slug}_p{pno:03d}_c{ci:02d}",
                    "provider": provider, "document": doc, "page": pno, "text": ch,
                    "section": sec, "kind": "text",
                })
                n_text += 1
            # tables: row sentences packed into chunks, each chunk repeats the table title
            for ti, (title, lines) in enumerate(page_tables[pno - 1]):
                pack, ln, parts = [], 0, 0
                limit = int(chunk_size * 1.5)
                for line in lines + [None]:
                    if line is None or (pack and ln + len(line) > limit):
                        if pack:
                            body = (f"Table: {title}\n" if title else "Table:\n") + "\n".join(pack)
                            chunks.append({
                                "chunk_id": f"{provider}_{slug}_p{pno:03d}_t{ti:02d}_{parts:02d}",
                                "provider": provider, "document": doc, "page": pno,
                                "text": body, "section": title or section, "kind": "table",
                            })
                            n_tab += 1
                            parts += 1
                        pack, ln = [], 0
                        if line is None:
                            break
                    pack.append(line)
                    ln += len(line) + 1
        if verbose:
            print(f"  {provider:<11} {doc:<50} {len(pages):>3} pages -> {n_text:>4} text + {n_tab:>3} table chunks")
            if n_text == 0:
                print(f"  WARNING: no text extracted from {doc} - is it a scanned PDF? (needs OCR)")
    return chunks


_COVER_LEVELS = [(r"essential", "Essentials OSHC"), (r"comprehensive", "Comprehensive OSHC"),
                 (r"advantage", "Advantage OSHC"), (r"standard", "Standard OSHC")]


def cover_level(document: str) -> str:
    """Product level named in the file name, e.g. Medibank 'Essentials' vs
    'Comprehensive'. Insurers sell more than one level and the limits differ, so
    mixing levels is the same error as mixing insurers, one level down.
    '' when a document covers every level (e.g. a member guide)."""
    name = document.lower()
    for pat, label in _COVER_LEVELS:
        if re.search(pat, name):
            return label
    return ""


def embed_text(c: dict) -> str:
    """What the retriever sees: insurer + section + text. The text shown to the
    student and the LLM is c['text'] alone."""
    sec = c.get("section") or ""
    lvl = cover_level(c["document"])
    head = provider_label(c["provider"]) + (f" {lvl}" if lvl else "") + \
        (f" | {sec}" if sec and sec not in c["text"][:80] else "")
    return f"{head} | {c['text']}"


# ==========================================================================
# 4. Embedding + BM25
# ==========================================================================

def _ollama_post(path: str, payload: dict, timeout: int = 300) -> dict:
    url = SETTINGS["ollama_host"].rstrip("/") + path
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="ignore")
        if "not found" in body.lower():
            raise SystemExit(f"Ollama model missing: {body}\n  run: ollama pull {payload.get('model')}")
        raise
    except urllib.error.URLError:
        raise SystemExit(f"Can't reach Ollama at {SETTINGS['ollama_host']}. "
                         f"Start it (open the Ollama app or run `ollama serve`).")


class Embedder:
    """Same interface for every backend. Vectors are L2-normalised, so dot == cosine."""

    def __init__(self, kind: str, model: str = ""):
        self.kind = kind
        self.model = model or EMBED_DEFAULTS[kind]
        self._st = None
        self._tfidf = None

    @staticmethod
    def _norm(m) -> np.ndarray:
        m = np.asarray(m, dtype=np.float32)
        return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)

    def _prefix(self, texts: List[str], is_query: bool) -> List[str]:
        if "nomic" in self.model:
            p = "search_query: " if is_query else "search_document: "
            return [p + t for t in texts]
        if "bge" in self.model and is_query:
            return ["Represent this sentence for searching relevant passages: " + t for t in texts]
        return texts

    def encode(self, texts: List[str], is_query: bool = False, batch: int = 32) -> np.ndarray:
        if is_query and len(texts) == 1:
            key = texts[0]
            cache = self.__dict__.setdefault("_qcache", {})
            if key not in cache:
                if len(cache) > 512:
                    cache.clear()
                cache[key] = self._encode(texts, True, batch)
            return cache[key]
        return self._encode(texts, is_query, batch)

    def _encode(self, texts: List[str], is_query: bool, batch: int) -> np.ndarray:
        if self.kind == "ollama":
            texts = self._prefix(texts, is_query)
            vecs = []
            for i in range(0, len(texts), batch):
                r = _ollama_post("/api/embed", {"model": self.model, "input": texts[i:i + batch],
                                                "keep_alive": SETTINGS["keep_alive"]})
                vecs.extend(r["embeddings"])
                if not is_query and len(texts) > batch:
                    print(f"\r  embedded {min(i + batch, len(texts))}/{len(texts)}", end="", flush=True)
            if not is_query and len(texts) > batch:
                print()
            return self._norm(vecs)
        if self.kind == "st":
            if self._st is None:
                from sentence_transformers import SentenceTransformer
                self._st = SentenceTransformer(self.model)
            return self._norm(self._st.encode(self._prefix(texts, is_query), batch_size=batch,
                                              show_progress_bar=not is_query))
        if self.kind == "tfidf":
            if self._tfidf is None:
                from sklearn.feature_extraction.text import TfidfVectorizer
                self._tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                              stop_words="english", min_df=1)
                self._tfidf.fit(texts)
            return self._norm(self._tfidf.transform(texts).toarray())
        raise ValueError(f"unknown embedder {self.kind!r} (use ollama | st | tfidf)")


_STOP = None


def _tokens(text: str) -> List[str]:
    global _STOP
    if _STOP is None:
        try:
            from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
            _STOP = set(ENGLISH_STOP_WORDS)
        except ImportError:
            _STOP = set()
    toks = re.findall(r"[a-z0-9$%]+(?:[-'][a-z0-9]+)*", text.lower())
    out = []
    for t in toks:
        if t in _STOP or len(t) < 2 and not t.isdigit():
            continue
        # light stemming: claims -> claim, services -> service, periods -> period
        if len(t) > 4 and t.endswith("ies"):
            t = t[:-3] + "y"
        elif len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


class BM25:
    """Okapi BM25 over chunks - catches exact policy terms ('Medicare Benefits
    Schedule', '$30', 'repatriation') that embeddings can blur."""

    def __init__(self, docs: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(_tokens(d)) for d in docs]
        self.lens = np.array([sum(tf.values()) for tf in self.tfs], dtype=float)
        self.avg = float(self.lens.mean()) if len(self.lens) else 1.0
        df = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.post = defaultdict(list)
        for i, tf in enumerate(self.tfs):
            for t in tf:
                self.post[t].append(i)

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.tfs))
        for t in set(_tokens(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in self.post[t]:
                f = self.tfs[i][t]
                s[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
        return s


def expand_query(q: str) -> str:
    extra = []
    ql = q.lower()
    for pat, terms in QUERY_GLOSSARY.items():
        if re.search(pat, ql):
            extra.append(terms)
    if not extra:
        return q
    return q + " (" + " ".join(dict.fromkeys(" ".join(extra).split())) + ")"


# ==========================================================================
# Index: one folder per (embedder, chunk_size, overlap, version)
# ==========================================================================

def _index_key(embedder: str, model: str, chunk_size: int, overlap: int) -> str:
    m = re.sub(r"[^a-z0-9]+", "-", (model or EMBED_DEFAULTS[embedder]).lower()).strip("-")
    tb = "" if SETTINGS["tables"] else "_notables"
    return f"{PIPELINE_VERSION}_{embedder}-{m}_cs{chunk_size}_ov{overlap}{tb}"


def index_dir_for(chunk_size: int = None, chunk_overlap: int = None,
                  embedder: str = None, embed_model: str = None) -> str:
    return os.path.join(
        SETTINGS["index_dir"],
        _index_key(embedder or SETTINGS["embedder"], embed_model or SETTINGS["embed_model"],
                   chunk_size or SETTINGS["chunk_size"],
                   SETTINGS["chunk_overlap"] if chunk_overlap is None else chunk_overlap))


# pipeline_adapter.py checks these two paths to decide real pipeline vs mock.
INDEX_PATH = os.path.join(index_dir_for(), "embeddings.npy")
CHUNKS_PATH = os.path.join(index_dir_for(), "chunks.json")


def index_ready(chunk_size: int = None) -> bool:
    d = index_dir_for(chunk_size)
    return os.path.exists(os.path.join(d, "embeddings.npy")) and os.path.exists(os.path.join(d, "chunks.json"))


if __name__ != "__main__" and not os.path.exists(INDEX_PATH) and not os.environ.get("OSHC_QUIET"):
    import sys as _sys
    print(f"\n*** OSHC pipeline: no index at {os.path.dirname(INDEX_PATH)}\n"
          f"*** pipeline_adapter will fall back to its MOCK (random fake answers).\n"
          f"*** Run:  python rag_pipeline.py build   before evaluating.\n", file=_sys.stderr)


class Index:
    def __init__(self, chunks: List[dict], vectors: np.ndarray, embedder: Embedder, meta: dict):
        self.chunks = chunks
        self.vectors = vectors
        self.embedder = embedder
        self.meta = meta
        self.providers = np.array([c["provider"] for c in chunks])
        self.bm25 = BM25([embed_text(c) for c in chunks])
        self._pos = {c["chunk_id"]: i for i, c in enumerate(chunks)}

    def following(self, chunk: dict, n: int = 1) -> List[dict]:
        """The next n text chunks of the same document (reading order)."""
        i = self._pos.get(chunk["chunk_id"])
        out = []
        if i is None or chunk.get("kind") == "table":
            return out
        j = i + 1
        while j < len(self.chunks) and len(out) < n:
            c = self.chunks[j]
            if c["document"] != chunk["document"] or c["provider"] != chunk["provider"]:
                break
            if c.get("kind", "text") == "text":
                out.append(c)
            j += 1
        return out

    def dedupe(self, hits: List[Tuple[dict, float]], threshold: float) -> List[Tuple[dict, float]]:
        """Keep rank order but skip chunks nearly identical to one already kept
        (e.g. the same waiting-period table in Bupa's brochure and its guide)."""
        kept, vecs = [], []
        for c, s in hits:
            v = self.vectors[self._pos[c["chunk_id"]]]
            if any(float(v @ u) >= threshold for u in vecs):
                continue
            kept.append((c, s))
            vecs.append(v)
        return kept

    def _mask(self, provider, include_shared):
        if provider is None:
            return np.ones(len(self.chunks), dtype=bool)
        allowed = {provider} | (SHARED_PROVIDERS if include_shared else set())
        mask = np.isin(self.providers, list(allowed))
        if provider not in set(self.providers.tolist()):
            known = sorted(set(self.providers.tolist()))
            raise ValueError(f"No chunks for provider {provider!r}. Known providers: {known}")
        return mask

    def search(self, question: str, provider: Optional[str], top_k: int,
               include_shared: bool = False, retriever: str = "hybrid",
               search_query: Optional[str] = None, pool: Optional[int] = None) -> List[Tuple[dict, float]]:
        """Returns [(chunk, dense_cosine)] in rank order. The provider mask is
        applied BEFORE ranking, so a filtered search never sees other insurers."""
        sq = search_query or question
        mask = self._mask(provider, include_shared)
        n_allowed = int(mask.sum())
        k = min(pool or top_k, n_allowed)

        dense = self.vectors @ self.embedder.encode([sq], is_query=True)[0]
        if retriever == "dense":
            order = np.argsort(-np.where(mask, dense, -np.inf))[:k]
        elif retriever == "bm25":
            bm = np.where(mask, self.bm25.scores(sq), -np.inf)
            order = np.lexsort((-np.where(mask, dense, -np.inf), -bm))[:k]  # dense breaks ties
        elif retriever == "hybrid":
            rk = SETTINGS["rrf_k"]
            d_rank = np.empty(len(dense)); d_rank[np.argsort(-np.where(mask, dense, -np.inf))] = np.arange(len(dense))
            bm = self.bm25.scores(sq)
            b_rank = np.empty(len(bm)); b_rank[np.argsort(-np.where(mask, bm, -np.inf))] = np.arange(len(bm))
            fused = 1.0 / (rk + d_rank + 1) + np.where(bm > 0, 1.0 / (rk + b_rank + 1), 0.0)
            order = np.argsort(-np.where(mask, fused, -np.inf))[:k]
        else:
            raise ValueError(f"unknown retriever {retriever!r} (hybrid | dense | bm25)")
        return [(self.chunks[i], float(dense[i])) for i in order]


def build_index(chunk_size: int = None, chunk_overlap: int = None, embedder: str = None,
                embed_model: str = None, verbose: bool = True) -> str:
    cs = chunk_size or SETTINGS["chunk_size"]
    ov = SETTINGS["chunk_overlap"] if chunk_overlap is None else chunk_overlap
    kind = embedder or SETTINGS["embedder"]
    model = embed_model or SETTINGS["embed_model"] or EMBED_DEFAULTS[kind]
    out = index_dir_for(cs, ov, kind, model)

    if verbose:
        print(f"Building index  chunk_size={cs} overlap={ov} embedder={kind}:{model} tables={SETTINGS['tables']}")
    t0 = time.time()
    chunks = build_chunks(cs, ov, verbose=verbose)
    emb = Embedder(kind, model)
    vecs = emb.encode([embed_text(c) for c in chunks])

    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "embeddings.npy"), vecs)
    with open(os.path.join(out, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=1)
    if kind == "tfidf":
        with open(os.path.join(out, "tfidf.pkl"), "wb") as f:
            pickle.dump(emb._tfidf, f)
    meta = {"version": PIPELINE_VERSION, "chunk_size": cs, "chunk_overlap": ov, "embedder": kind,
            "embed_model": model, "tables": SETTINGS["tables"], "n_chunks": len(chunks),
            "n_table_chunks": sum(1 for c in chunks if c.get("kind") == "table"),
            "dim": int(vecs.shape[1]),
            "providers": dict(Counter(c["provider"] for c in chunks)),
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "build_seconds": round(time.time() - t0, 1)}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    _INDEX_CACHE.pop(out, None)
    if verbose:
        print(f"Done: {len(chunks)} chunks ({meta['n_table_chunks']} from tables), dim {vecs.shape[1]}, "
              f"{meta['build_seconds']}s -> {out}")
        print("  per provider:", ", ".join(f"{k}={v}" for k, v in sorted(meta["providers"].items())))
    return out


_INDEX_CACHE: Dict[str, Index] = {}


def load_index(chunk_size: int = None, chunk_overlap: int = None, auto_build: bool = True) -> Index:
    d = index_dir_for(chunk_size, chunk_overlap)
    if d in _INDEX_CACHE:
        return _INDEX_CACHE[d]
    if not os.path.exists(os.path.join(d, "chunks.json")):
        if not auto_build:
            raise SystemExit(f"No index at {d}. Run: python rag_pipeline.py build")
        build_index(chunk_size, chunk_overlap)
    with open(os.path.join(d, "chunks.json"), encoding="utf-8") as f:
        chunks = json.load(f)
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    emb = Embedder(meta["embedder"], meta["embed_model"])
    if meta["embedder"] == "tfidf":
        with open(os.path.join(d, "tfidf.pkl"), "rb") as f:
            emb._tfidf = pickle.load(f)
    idx = Index(chunks, np.load(os.path.join(d, "embeddings.npy")), emb, meta)
    _INDEX_CACHE[d] = idx
    return idx


# ==========================================================================
# Optional re-ranking
# ==========================================================================

_RERANKER = None


def rerank(question: str, hits: List[Tuple[dict, float]], top_k: int) -> List[Tuple[dict, float]]:
    """Cross-encoder reads question + passage together - slower but more precise
    than either retriever. Needs `pip install sentence-transformers` (downloads
    the model once)."""
    global _RERANKER
    if _RERANKER is None:
        from sentence_transformers import CrossEncoder
        _RERANKER = CrossEncoder(SETTINGS["rerank_model"])
    scores = _RERANKER.predict([(question, embed_text(c)) for c, _ in hits])
    order = np.argsort(-np.asarray(scores))[:top_k]
    return [hits[i] for i in order]


# ==========================================================================
# 6. Generation
# ==========================================================================

SYSTEM_PROMPT = """You are OSHC Navigator, an assistant that explains Overseas Student Health Cover (OSHC) policies to international students in Australia in plain English.

Rules:
1. Answer ONLY using the numbered passages provided. Do not use outside knowledge.
2. If the passages do not contain the answer, reply exactly: "{refusal}" and nothing else.
3. After every fact, cite the passage number(s) it came from in square brackets, e.g. [1] or [2][3].
4. Every passage is labelled with its insurer, and sometimes with a cover level, e.g. "Medibank (Essentials OSHC)" or "Medibank (Comprehensive OSHC)". Never present one insurer's terms as if they belong to another. If passages from different insurers or different cover levels give different figures, give each one and name the insurer or cover level it applies to; never merge figures from different levels.
5. If the passages don't mention the exact condition or service asked about but state a general rule that clearly applies (for example that GP or doctor visits are covered), give that rule, cite it, and say that the documents don't mention the specific condition by name.
6. Never recommend an insurer or say which is best or cheapest. Never add facts from general knowledge (such as how long courses or visas "typically" last); every number you write must appear in the passages.
7. If the answer depends on something the student hasn't told you (for example how long their policy is, or whether a medicine is on prescription), do not assume: give the answer for each case, e.g. "If your policy is 2 years or longer, there is no waiting period; if it is shorter, the waiting period is 12 months."
8. Quote dollar amounts, percentages and time periods exactly as written. Include conditions and exceptions that change the answer (for example "only if the policy is 2 years or longer").
9. Start with the direct answer in the first sentence (yes / no / the amount / the time period), then give the conditions. Two to five sentences, no preamble, no "According to the passages".
10. Do not give medical advice and do not guess prices or rules that are not in the passages."""

REPAIR_PROMPT = """Your answer contains these figures that do not appear in the passages: {bad}. Rewrite the answer using only figures that appear in the passages, keeping the [n] citations. If the passages don't give the figure, say so instead of guessing. Reply with the corrected answer only."""

REWRITE_PROMPT = """Rewrite the student's question about Overseas Student Health Cover as a short search query using the wording an insurance policy document would use (e.g. "script" -> "prescription medicine", "paramedics" -> "ambulance", "before I arrived" -> "pre-existing condition"). Keep any insurer name. Reply with the query only."""


def _merge_overlap(a: str, b: str, max_overlap: int = 200) -> str:
    """Join two consecutive chunks without repeating their overlapping text."""
    for k in range(min(max_overlap, len(a), len(b)), 10, -1):
        if a.endswith(b[:k]):
            return a + b[k:]
    return a + " " + b


def context_texts(hits: List[Tuple[dict, float]], idx: Optional["Index"], neighbors: int,
                  max_chars: int = 0) -> List[str]:
    """Text given to the LLM for each hit: the chunk plus its following chunk(s)
    unless those were retrieved anyway. Neighbours are added in rank order
    until max_chars is reached, so the best hits get the extra context."""
    texts = []
    got = {c["chunk_id"] for c, _ in hits}
    budget = (max_chars or 10 ** 9) - sum(len(c["text"]) for c, _ in hits)
    for c, _ in hits:
        t = c["text"]
        if idx is not None and neighbors > 0 and budget > 0:
            for nb in idx.following(c, neighbors):
                if nb["chunk_id"] in got:
                    break
                note = f" [continues on page {nb['page']}]" if nb["page"] != c["page"] else ""
                before = len(t)
                t = _merge_overlap(t, (note + " " if note else "") + nb["text"])
                budget -= len(t) - before
                if budget <= 0:
                    break
        texts.append(t)
    return texts


def format_context(hits: List[Tuple[dict, float]], texts: Optional[List[str]] = None) -> str:
    blocks = []
    for i, (c, _) in enumerate(hits, start=1):
        sec = f" - section: {c['section']}" if c.get("section") else ""
        body = texts[i - 1] if texts else c["text"]
        lvl = cover_level(c["document"])
        who = provider_label(c["provider"]) + (f" ({lvl})" if lvl else "")
        blocks.append(f"[{i}] {who} - {c['document']}, page {c['page']}{sec}\n{body}")
    return "\n\n".join(blocks)


def build_messages(question: str, hits: List[Tuple[dict, float]], provider: Optional[str],
                   texts: Optional[List[str]] = None) -> List[dict]:
    if provider:
        who = (f"The student is insured with {provider_label(provider)}. "
               f"Answer for {provider_label(provider)} only.")
        if any(c["provider"] in SHARED_PROVIDERS for c, _ in hits):
            who += (" Passages labelled Department of Health are government rules that apply to "
                    "every insurer; you may use them too, and say that they are government rules.")
    else:
        who = "The student has not said which insurer they are with."
    user = (f"{who}\n\nPassages:\n{format_context(hits, texts)}\n\n"
            f"Question: {question}\n\nAnswer (with [n] citations):")
    return [{"role": "system", "content": SYSTEM_PROMPT.format(refusal=REFUSAL_TEXT)},
            {"role": "user", "content": user}]


def _cache_path() -> str:
    return os.path.join(SETTINGS["index_dir"], "llm_cache.json")


_LLM_CACHE: Optional[dict] = None


def _cache_get(key):
    global _LLM_CACHE
    if not SETTINGS["cache_llm"]:
        return None
    if _LLM_CACHE is None:
        try:
            with open(_cache_path(), encoding="utf-8") as f:
                _LLM_CACHE = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            _LLM_CACHE = {}
    return _LLM_CACHE.get(key)


def _cache_put(key, value):
    if not SETTINGS["cache_llm"] or _LLM_CACHE is None:
        return
    _LLM_CACHE[key] = value
    os.makedirs(os.path.dirname(_cache_path()), exist_ok=True)
    tmp = _cache_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_LLM_CACHE, f)
    os.replace(tmp, _cache_path())


def _llm_options() -> dict:
    return {"temperature": SETTINGS["temperature"], "seed": 42, "num_ctx": SETTINGS["num_ctx"],
            "num_predict": SETTINGS["max_answer_tokens"]}


def _llm_key(messages: List[dict]) -> str:
    return hashlib.sha256(json.dumps([SETTINGS["llm_model"], SETTINGS["temperature"],
                                      SETTINGS["max_answer_tokens"], messages]).encode()).hexdigest()


def generate(messages: List[dict]) -> str:
    """Deterministic (temperature 0, fixed seed) and cached, so re-running
    evaluate.py gives identical answers and is fast."""
    key = _llm_key(messages)
    hit = _cache_get(key)
    if hit is not None:
        return hit
    r = _ollama_post("/api/chat", {
        "model": SETTINGS["llm_model"], "messages": messages, "stream": False,
        "keep_alive": SETTINGS["keep_alive"], "options": _llm_options(),
    })
    text = r["message"]["content"].strip()
    _cache_put(key, text)
    return text


def generate_stream(messages: List[dict]):
    """Yields the answer piece by piece as the model writes it, so a user sees
    the first words in a second or two instead of waiting for the whole answer.
    Cached answers are replayed instantly."""
    key = _llm_key(messages)
    hit = _cache_get(key)
    if hit is not None:
        yield hit
        return
    url = SETTINGS["ollama_host"].rstrip("/") + "/api/chat"
    payload = {"model": SETTINGS["llm_model"], "messages": messages, "stream": True,
               "keep_alive": SETTINGS["keep_alive"], "options": _llm_options()}
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    parts = []
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            for line in r:
                if not line.strip():
                    continue
                msg = json.loads(line)
                piece = msg.get("message", {}).get("content", "")
                if piece:
                    parts.append(piece)
                    yield piece
                if msg.get("done"):
                    break
    except urllib.error.URLError:
        raise SystemExit(f"Can't reach Ollama at {SETTINGS['ollama_host']}. "
                         f"Start it (open the Ollama app or run `ollama serve`).")
    _cache_put(key, "".join(parts).strip())


def rewrite_question(question: str) -> str:
    out = generate([{"role": "system", "content": REWRITE_PROMPT},
                    {"role": "user", "content": question}])
    out = out.strip().strip('"').splitlines()[0] if out.strip() else ""
    return out if 3 <= len(out) <= 300 else question


CONDENSE_PROMPT = """You turn a follow-up question into a standalone question about Overseas Student Health Cover. Use the conversation only to fill in what the follow-up refers to (the insurer, the service, the topic). Do not answer it. Reply with the standalone question only."""


def condense_question(question: str, history: List[dict]) -> str:
    """'What about pregnancy?' after a waiting-period question becomes
    'What is the waiting period for pregnancy?'. Only the last few turns are used."""
    turns = [h for h in history if h.get("role") in ("user", "assistant") and h.get("content")][-4:]
    if not turns:
        return question
    convo = "\n".join(f"{'Student' if h['role'] == 'user' else 'Assistant'}: {h['content'][:400]}" for h in turns)
    out = generate([{"role": "system", "content": CONDENSE_PROMPT},
                    {"role": "user", "content": f"Conversation:\n{convo}\n\nFollow-up: {question}\n\nStandalone question:"}])
    out = out.strip().strip('"').splitlines()[0].strip() if out.strip() else ""
    return out if 3 <= len(out) <= 300 else question


def is_refusal(answer: str) -> bool:
    a = answer.strip().lower().replace("’", "'")
    if not a:
        return True
    return any(m in a for m in _REFUSAL_MARKERS)


def parse_citations(answer: str, n: int) -> List[int]:
    nums = set()
    for grp in re.findall(r"\[([\d,\s\-–]+)\]", answer):
        for part in re.split(r"[,\s]+", grp.strip()):
            if re.fullmatch(r"\d+[-–]\d+", part):
                a, b = map(int, re.split(r"[-–]", part))
                nums.update(range(a, b + 1))
            elif part.isdigit():
                nums.add(int(part))
    return sorted(i for i in nums if 1 <= i <= n)


_NUM_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
              "seven": "7", "eight": "8", "nine": "9", "ten": "10", "twelve": "12",
              "fourteen": "14", "thirty": "30", "sixty": "60", "ninety": "90"}


def _numbers(text: str) -> List[str]:
    """Figures a student would act on: $ amounts, percentages, counts of
    days/weeks/months/years. Citation markers like [2] are ignored."""
    t = re.sub(r"\[[\d,\s\-–]+\]", " ", text)
    t = re.sub(r"\b(" + "|".join(_NUM_WORDS) + r")\b", lambda m: _NUM_WORDS[m.group(1).lower()], t, flags=re.I)
    out = []
    for m in re.finditer(r"\$\s?\d[\d,]*(?:\.\d+)?|\d+(?:\.\d+)?\s?%|\d[\d,]*(?:\.\d+)?", t):
        v = re.sub(r"[\s,]", "", m.group(0))
        if v.endswith(".00"):
            v = v[:-3]
        out.append(v)
    return out


def verify_numbers(answer_text: str, evidence: List[str]) -> List[str]:
    """Numbers in the answer that do not appear anywhere in the passages it
    cites - the most harmful kind of hallucination for a student ('$50' vs
    '$30'). Returns the unsupported ones; [] means every figure checks out."""
    have = set()
    for e in evidence:
        have.update(_numbers(e))
    bare = {h.lstrip("$").rstrip("%") for h in have}
    bad = []
    for n in _numbers(answer_text):
        if n in have or n.lstrip("$").rstrip("%") in bare:
            continue
        if re.fullmatch(r"\d{4}", n) and n.startswith(("19", "20")):
            continue          # a year in a date
        if n == "000":
            continue          # Australia's emergency number, not a policy figure
        bad.append(n)
    return sorted(set(bad))


# ==========================================================================
# The public functions
# ==========================================================================

def _resolve(kw: dict) -> dict:
    s = dict(kw)
    s["top_k"] = s.get("top_k") or SETTINGS["top_k"]
    for k, sk in (("min_score", "min_score"), ("include_shared", "include_shared"),
                  ("expand", "expand_query"), ("rewrite", "rewrite_query"),
                  ("detect_provider", "detect_provider"), ("dedupe", "dedupe"),
                  ("guard_recommendations", "guard_recommendations")):
        if s.get(k) is None:
            s[k] = SETTINGS[sk]
    for k in ("llm", "retriever", "reranker"):
        s[k] = s.get(k) or SETTINGS[k]
    return s


def retrieve(question: str, provider: Optional[str] = None, history: Optional[List[dict]] = None,
             **kw) -> dict:
    """Everything up to (not including) the LLM answer. Returns a context dict
    that generate/stream steps finish off."""
    t0 = time.time()
    s = _resolve(kw)
    provider = normalise_provider(provider)
    llm = s["llm"]

    if is_small_talk(question):
        return {"t0": t0, "question": question, "standalone": question, "provider": provider,
                "switched": False, "note": None, "search_query": question, "hits": [], "texts": [],
                "idx": load_index(s.get("chunk_size"), s.get("chunk_overlap")), "settings": s,
                "reason": "small_talk", "messages": None}

    standalone = question
    # "which insurer is best?" gets a fixed reply, so there is nothing to rewrite
    if history and llm != "none" and not (s["guard_recommendations"] and is_recommendation_request(question)):
        standalone = condense_question(question, history)

    note = None
    named = providers_mentioned(question) or providers_mentioned(standalone)
    selected = provider
    if s["detect_provider"] and len(named) == 1 and named[0] != provider:
        # the student's own words ("I'm with Bupa") beat a stale dropdown choice -
        # answering from another insurer's documents is the error this project exists to prevent
        provider = named[0]
        note = (f"You mentioned {provider_label(provider)}, so I searched {provider_label(provider)}'s documents"
                + (f" instead of {provider_label(selected)}'s." if selected else "."))
    elif provider and named and provider not in named:
        note = (f"The question mentions {', '.join(provider_label(p) for p in named)}, "
                f"but answers come from {provider_label(provider)}'s documents only.")
    if re.search(r"\bmedicare\b", question, re.I) and re.search(
            r"\b(choose|chose|picked?|with|insurer|provider|policy|oshc)\b", question, re.I) and not named:
        note = ("Medicare is Australia's public health system, not an OSHC insurer. "
                "Did you mean Medibank?" + (f" Answers below come from {provider_label(provider)}'s documents."
                                            if provider else ""))

    if s["guard_recommendations"] and is_recommendation_request(question):
        return {"t0": t0, "question": question, "standalone": standalone, "provider": provider,
                "switched": provider != selected,
                "note": note, "search_query": standalone, "hits": [], "texts": [],
                "idx": load_index(s.get("chunk_size"), s.get("chunk_overlap")), "settings": s,
                "reason": "recommendation_request", "messages": None}

    # a rewritten follow-up can drop the student's own words ("GP"), so search with both
    search_query = standalone if standalone == question else f"{standalone} {question}"
    if s["rewrite"] and llm != "none":
        search_query = rewrite_question(standalone)
    if s["expand"]:
        search_query = expand_query(search_query)

    idx = load_index(s.get("chunk_size"), s.get("chunk_overlap"))
    top_k = s["top_k"]
    pool = top_k
    if s["reranker"] == "cross-encoder":
        pool = max(pool, SETTINGS["rerank_pool"])
    if s["dedupe"] and s["dedupe"] < 1:
        pool = max(pool, top_k * 3)
    hits = idx.search(standalone, provider, top_k, s["include_shared"], s["retriever"],
                      search_query=search_query, pool=pool)
    if s["reranker"] == "cross-encoder" and hits:
        hits = rerank(standalone, hits, len(hits))
    if s["dedupe"] and s["dedupe"] < 1:
        hits = idx.dedupe(hits, s["dedupe"])
    hits = hits[:top_k]

    reason = None
    best = max((sc for _, sc in hits), default=0.0)
    if not hits or (s["min_score"] > 0 and best < s["min_score"]):
        reason = "low_retrieval_score"

    texts = context_texts(hits, idx, SETTINGS["neighbors"], SETTINGS["max_context_chars"]) if hits else []
    return {"t0": t0, "question": question, "standalone": standalone, "provider": provider,
            "switched": provider != selected,
            "note": note, "search_query": search_query, "hits": hits, "texts": texts,
            "idx": idx, "settings": s, "reason": reason,
            "messages": build_messages(standalone if standalone == question else
                                       f"{question}\n(In context, this means: {standalone})",
                                       hits, provider, texts) if hits and not reason else None}


def finish(ctx: dict, answer_text: Optional[str]) -> dict:
    """Turn a context + the model's answer into the result dict."""
    s, hits, idx = ctx["settings"], ctx["hits"], ctx["idx"]
    llm, reason = s["llm"], ctx["reason"]
    if reason == "recommendation_request":
        answer_text = RECOMMENDATION_REPLY
    elif reason == "small_talk":
        answer_text = SMALL_TALK_REPLY
    elif reason:
        answer_text = REFUSAL_TEXT
    elif llm == "none":
        answer_text = hits[0][0]["text"]
    elif is_refusal(answer_text or ""):
        reason = "model_declined"
    answer_text = (answer_text or "").strip()
    # a small model sometimes copies the "[n]" placeholder from an instruction
    answer_text = re.sub(r"\s*\[n\]", "", answer_text).strip()
    if not reason and llm != "none":
        answer_text = soften_bare_lead(strip_meta(strip_inline_refs(answer_text)))
    contact = None
    if reason in ("low_retrieval_score", "model_declined"):
        answer_text, contact = helpful_refusal(ctx["provider"], idx)

    chunks = [{"chunk_id": c["chunk_id"], "provider": c["provider"], "document": c["document"],
               "page": int(c["page"]), "text": c["text"], "score": round(sc, 4)} for c, sc in hits]
    refused = reason is not None
    real_answer = not refused and llm != "none"
    cites = parse_citations(answer_text, len(hits)) if real_answer else []
    if real_answer and not cites:
        # The model stated figures but cited nothing ("the number is 1800 888 942").
        # If a retrieved passage contains every one of those figures, cite it.
        figs = _numbers(answer_text)
        for j, t in enumerate(ctx["texts"], 1):
            if figs and not verify_numbers(" ".join(figs), [t]):
                cites = [j]
                answer_text = answer_text.rstrip() + f" [{j}]"
                break
    sources = [dict(chunks[i - 1], section=hits[i - 1][0].get("section", ""),
                    cover_level=cover_level(hits[i - 1][0]["document"]), n=i) for i in cites]
    evidence = [ctx["texts"][i - 1] for i in cites] if cites else ctx["texts"]
    unverified = verify_numbers(answer_text, evidence) if real_answer else []
    # A small model often states the right figure but cites the wrong passage
    # number. If the figure is in another retrieved passage, cite that one.
    added = []
    for num in list(unverified):
        for j, t in enumerate(ctx["texts"], 1):
            if j not in cites and not verify_numbers(num, [t]):
                cites = sorted(set(cites) | {j})
                added.append(j)
                unverified.remove(num)
                break
    if added:
        sources = [dict(chunks[i - 1], section=hits[i - 1][0].get("section", ""),
                        cover_level=cover_level(hits[i - 1][0]["document"]), n=i) for i in cites]
    cited_providers = sorted({hits[i - 1][0]["provider"] for i in cites})

    return {
        "answer": answer_text,
        "switched_provider": ctx.get("switched", False),
        "refused": refused,
        "chunks": chunks,
        "sources": sources,
        "citations": cites,
        "grounded": (not real_answer) or bool(cites),
        "verified": (not real_answer) or (bool(cites) and not unverified),
        "unverified_numbers": unverified,
        "citations_added": sorted(set(added)),
        "contact": contact,
        "cited_providers": cited_providers,
        "mixed_providers": len(set(cited_providers) - SHARED_PROVIDERS) > 1,   # government rules apply to all
        "provider": ctx["provider"],
        "refusal_reason": reason,
        "note": ctx["note"],
        "standalone_question": ctx["standalone"] if ctx["standalone"] != ctx["question"] else None,
        "search_query": ctx["search_query"],
        "settings": {"top_k": s["top_k"], "chunk_size": idx.meta["chunk_size"],
                     "chunk_overlap": idx.meta["chunk_overlap"], "embedder": idx.meta["embedder"],
                     "embed_model": idx.meta["embed_model"], "retriever": s["retriever"],
                     "expand_query": s["expand"], "rewrite_query": s["rewrite"], "reranker": s["reranker"],
                     "dedupe": s["dedupe"], "llm": llm,
                     "llm_model": SETTINGS["llm_model"] if llm != "none" else None,
                     "min_score": s["min_score"], "include_shared": s["include_shared"],
                     "neighbors": SETTINGS["neighbors"]},
        "latency_s": round(time.time() - ctx["t0"], 2),
    }


def run_query(question: str, provider: Optional[str] = None, top_k: Optional[int] = None,
              chunk_size: Optional[int] = None, chunk_overlap: Optional[int] = None,
              min_score: Optional[float] = None, include_shared: Optional[bool] = None,
              llm: Optional[str] = None, retriever: Optional[str] = None,
              expand: Optional[bool] = None, rewrite: Optional[bool] = None,
              reranker: Optional[str] = None, detect_provider: Optional[bool] = None,
              dedupe: Optional[float] = None, history: Optional[List[dict]] = None) -> dict:
    """
    Answer one question.

    provider   None -> search all insurers (baseline); "bupa" etc. -> only that insurer.
    history    earlier turns [{"role": "user"|"assistant", "content": ...}] so follow-ups
               like "what about pregnancy?" work. Leave None for evaluation.
    Every other argument overrides SETTINGS for this call only (None = use SETTINGS).

    Returns {
      "answer", "refused",
      "refusal_reason": None | "low_retrieval_score" | "model_declined" | "recommendation_request" | "small_talk" | "unsupported_no" | "unsupported_answer",
      "chunks":   retrieved, rank order, each exactly {"chunk_id","provider","document","page","text","score"}
      "sources":  only the chunks the answer cites, plus "section" and "n"
      "citations": [1, 3],
      "grounded": False if the answer cites nothing,
      "verified": True only if it cites something AND every $ / % / number in it appears in the cited text,
      "unverified_numbers": figures in the answer not found in its sources (after one repair attempt),
      "repaired_from": present only if the first answer had unsupported figures and was corrected,
      "citations_added": passages added to the sources because they contain a figure the answer used,
      "contact": when refused for an insurer, {"phone", "document", "page"} from that insurer's own PDF,
      "cited_providers", "mixed_providers": which insurers the answer drew on,
      "provider", "note", "standalone_question", "search_query", "settings", "latency_s"
    }
    """
    ctx = retrieve(question, provider, history=history, top_k=top_k, chunk_size=chunk_size,
                   chunk_overlap=chunk_overlap, min_score=min_score, include_shared=include_shared,
                   llm=llm, retriever=retriever, expand=expand, rewrite=rewrite, reranker=reranker,
                   detect_provider=detect_provider, dedupe=dedupe)
    text = None
    if ctx["messages"] and ctx["settings"]["llm"] != "none":
        text = generate(ctx["messages"])
    result = finish(ctx, text)
    return _maybe_repair(ctx, result)


def _maybe_repair(ctx: dict, result: dict) -> dict:
    result = _repair(ctx, result)
    if not result["refused"] and result.get("citations") and ctx["settings"]["llm"] != "none":
        evidence = [ctx["texts"][i - 1] for i in result["citations"] if i <= len(ctx["texts"])]
        if unsupported_no(ctx["standalone"], result["answer"], evidence):
            result = _as_refusal(ctx, result, "unsupported_no")
    # The rule the whole system rests on: an answer comes from the documents or it is
    # not given. After every repair attempt, an answer that still cites nothing, or
    # states a figure its sources don't contain, becomes the honest "not in your
    # documents" reply instead of being shown with a warning.
    if (not result["refused"] and ctx["settings"]["llm"] != "none" and SETTINGS["strict_grounding"]
            and (not result.get("citations") or result.get("unverified_numbers"))):
        trimmed = _drop_unsupported_sentences(result["answer"], result.get("unverified_numbers") or [])
        if trimmed and trimmed != result["answer"]:
            # keep what the documents do support, if anything with a source is left
            kept = finish(ctx, trimmed)
            if not kept["refused"] and kept["citations"] and not kept["unverified_numbers"]:
                kept["repaired_from"] = result.get("repaired_from", result["answer"])
                return kept
        result = _as_refusal(ctx, result, "unsupported_answer")
    return result


def _drop_unsupported_sentences(answer: str, bad: List[str]) -> str:
    """Remove each sentence (or bullet line) that states a figure not found in the sources."""
    if not bad:
        return ""
    keep = []
    for part in re.split(r"(?<=[.!?])\s+|\n+", answer):
        if part.strip() and not any(b in part for b in bad):
            keep.append(part.strip())
    text = " ".join(keep).strip()
    return text if len(text) >= 25 else ""


def _as_refusal(ctx: dict, result: dict, reason: str) -> dict:
    text, contact = helpful_refusal(ctx["provider"], ctx["idx"])
    return dict(result, answer=text, contact=contact, refused=True, refusal_reason=reason,
                sources=[], citations=[], grounded=True, verified=True, unverified_numbers=[],
                cited_providers=[], mixed_providers=False, repaired_from=result["answer"])


def _repair(ctx: dict, result: dict) -> dict:
    """One self-correction pass when (a) the answer states figures its sources
    lack, (b) the question asks 'how much / how long / what deadline' and the
    answer gives no figure although the passages contain some, or (c) the answer
    says a flat "No" where the sources only exclude the claim during a waiting period."""
    if not (SETTINGS["repair"] and ctx["messages"]) or result["refused"] or ctx["settings"]["llm"] == "none":
        return result
    if not result["unverified_numbers"]:
        wants_figure = bool(_QUANTITY_Q_RE.search(ctx["standalone"]))
        if wants_figure and not _numbers(result["answer"]) and any(_numbers(t) for t in ctx["texts"]):
            fixed = generate(ctx["messages"] + [
                {"role": "assistant", "content": result["answer"]},
                {"role": "user", "content": MISSING_FIGURE_PROMPT}])
            new = finish(ctx, fixed)
            if (_numbers(new["answer"]) and not new["unverified_numbers"]) or new["refused"]:
                new["repaired_from"] = result["answer"]
                return new
        evidence = [ctx["texts"][i - 1] for i in result["citations"]] or ctx["texts"]
        if missing_waiting_period(ctx["standalone"], result["answer"], ctx["texts"]):
            fixed = generate(ctx["messages"] + [
                {"role": "assistant", "content": result["answer"]},
                {"role": "user", "content": WAITING_ADD_PROMPT}])
            new = finish(ctx, fixed)
            if (not new["refused"] and re.search(r"\bwait", new["answer"], re.I) and new["citations"]
                    and _numbers(new["answer"]) and not new["unverified_numbers"]):
                new["repaired_from"] = result["answer"]
                return new
        if needs_waiting_repair(ctx["standalone"], result["answer"], evidence):
            fixed = generate(ctx["messages"] + [
                {"role": "assistant", "content": result["answer"]},
                {"role": "user", "content": WAITING_REPAIR_PROMPT}])
            new = finish(ctx, fixed)
            # keep it only if it no longer opens with "No", still cites, and every figure checks out
            if (not new["refused"] and not _FLAT_NO_RE.match(new["answer"]) and new["citations"]
                    and _numbers(new["answer"]) and not new["unverified_numbers"]):
                new["repaired_from"] = result["answer"]
                return new
        return result
    fixed = generate(ctx["messages"] + [
        {"role": "assistant", "content": result["answer"]},
        {"role": "user", "content": REPAIR_PROMPT.format(bad=", ".join(result["unverified_numbers"]))}])
    new = finish(ctx, fixed)
    # keep the repair only if it is actually better
    if len(new["unverified_numbers"]) < len(result["unverified_numbers"]) or new["refused"]:
        new["repaired_from"] = result["answer"]
        return new
    return result


def stream_query(question: str, provider: Optional[str] = None, **kw):
    """Same as run_query but as a stream of events, for a chat UI:
         {"type": "sources", "chunks": [...], "provider": ..., "note": ...}   straight after retrieval
         {"type": "token", "text": "..."}                                     as the answer is written
         {"type": "replace", "text": "...", "reason": ...}   the final text differs from what was streamed:
                 "not_in_documents" (the model declined -> helpful refusal) or "figure" (a figure was corrected)
         {"type": "done", "result": {... same dict as run_query ...}}
    """
    ctx = retrieve(question, provider, **kw)
    yield {"type": "sources", "provider": ctx["provider"], "note": ctx["note"],
           "standalone_question": ctx["standalone"] if ctx["standalone"] != question else None,
           "chunks": [{"n": i, "chunk_id": c["chunk_id"], "provider": c["provider"],
                       "document": c["document"], "page": int(c["page"]),
                       "section": c.get("section", "")} for i, (c, _) in enumerate(ctx["hits"], 1)]}
    parts = []
    if ctx["messages"] and ctx["settings"]["llm"] != "none":
        for piece in generate_stream(ctx["messages"]):
            parts.append(piece)
            yield {"type": "token", "text": piece}
    streamed = "".join(parts)
    result = finish(ctx, streamed if parts else None)
    if not parts:
        yield {"type": "token", "text": result["answer"]}
    repaired = _maybe_repair(ctx, result)
    if repaired is not result or (parts and result["answer"] != streamed.strip()):
        # the UI swaps the streamed text for the final one
        why = ("not_in_documents" if repaired["refused"]
               else "figure" if repaired is not result and "repaired_from" in repaired else "updated")
        yield {"type": "replace", "text": repaired["answer"], "reason": why}
        result = repaired
    yield {"type": "done", "result": result}


def answer(question: str, provider: Optional[str] = None, **kw) -> dict:
    """For the frontend: like run_query, but if no provider is selected and the
    question names one ("Does Bupa cover..."), that provider is used."""
    kw.setdefault("detect_provider", True)
    kw.setdefault("include_shared", True)      # government rules apply to every insurer
    return run_query(question, provider=provider, **kw)


def answer_stream(question: str, provider: Optional[str] = None, **kw):
    """Streaming version of answer() for the frontend."""
    kw.setdefault("detect_provider", True)
    kw.setdefault("include_shared", True)
    return stream_query(question, provider=provider, **kw)


def warmup() -> float:
    """Load the index and the models into memory so the first real question is
    fast. Call once when the app starts. Returns seconds taken."""
    t0 = time.time()
    idx = load_index()
    idx.embedder.encode(["warm up"], is_query=True)
    if SETTINGS["llm"] != "none":
        try:
            _ollama_post("/api/chat", {"model": SETTINGS["llm_model"], "stream": False,
                                       "keep_alive": SETTINGS["keep_alive"],
                                       "messages": [{"role": "user", "content": "Hi"}],
                                       "options": {"num_predict": 1}})
        except SystemExit:
            pass
    return round(time.time() - t0, 1)


def compare_providers(question: str, providers: Optional[List[str]] = None, **kw) -> dict:
    """Ask the same question of every insurer separately - each answer comes only
    from that insurer's own documents - and return them side by side.

    This is the honest alternative to "which insurer is best?": the student sees
    exactly how the policies differ, with a page citation for every cell, and
    makes the choice themselves. It also shows the project's core finding (the
    insurers' terms differ, so mixing their documents gives wrong answers).
    """
    t0 = time.time()
    if is_recommendation_request(question):
        return {"question": question, "rows": [], "refused": True, "answer": RECOMMENDATION_REPLY,
                "latency_s": 0.0}
    providers = [normalise_provider(p) for p in (providers or list_providers())]
    kw.pop("detect_provider", None)
    rows = []
    for p in providers:
        r = run_query(question, provider=p, detect_provider=False, **kw)
        rows.append({"provider": p, "provider_name": provider_label(p), "answer": r["answer"],
                     "refused": r["refused"], "verified": r["verified"], "sources": r["sources"]})
    answered = [r for r in rows if not r["refused"]]
    return {"question": question, "rows": rows, "refused": False,
            "answered_by": [r["provider"] for r in answered],
            "latency_s": round(time.time() - t0, 2)}


def list_providers(chunk_size: int = None) -> List[str]:
    """Providers present in the index - for the frontend dropdown."""
    idx = load_index(chunk_size)
    return sorted(p for p in set(idx.providers.tolist()) if p not in SHARED_PROVIDERS)


# ==========================================================================
# CLI
# ==========================================================================

def _print_result(r: dict, title: str = "", show_answer: bool = True):
    if title:
        print(f"\n=== {title} ===")
    if show_answer:
        if r.get("note"):
            print(f"(note: {r['note']})")
        print(r["answer"])
    tag = f"  [refused: {r['refusal_reason']}]" if r["refused"] else ""
    tag += "" if r["grounded"] else "  [WARNING: answer cites no passage]"
    if r.get("unverified_numbers"):
        tag += f"  [WARNING: not found in sources: {', '.join(r['unverified_numbers'])}]"
    if r.get("mixed_providers"):
        tag += f"  [mixes insurers: {', '.join(provider_label(p) for p in r['cited_providers'])}]"
    print(f"\nRetrieved ({r['latency_s']}s){tag}:")
    cited = set(r["citations"])
    for i, c in enumerate(r["chunks"], 1):
        mark = "*" if i in cited else " "
        print(f" {mark}[{i}] {provider_label(c['provider']):<13} {c['document'][:38]:<38} p.{c['page']:<3} "
              f"score={c['score']:.3f}  {c['chunk_id']}")
    if cited:
        print("  (* = cited in the answer)")


_SHELL_RE = re.compile(r"^(cd|ls|pip3?|python3?|conda|rm|mv|cp|unzip|git|ollama|uvicorn|export|source|"
                       r"brew|mkdir|cat|sudo)\b(\s|$)")


def _looks_like_shell(line: str) -> bool:
    return bool(_SHELL_RE.match(line.strip())) or line.strip().startswith(("./", "~/", "/Users/"))


def _stream_print(question: str, provider: Optional[str], **kw) -> dict:
    """Print the answer as it is generated, then the sources."""
    result = None
    for ev in answer_stream(question, provider, **kw):
        if ev["type"] == "sources":
            if ev.get("standalone_question"):
                print(f"(understood as: {ev['standalone_question']})")
            if ev.get("note"):
                print(f"(note: {ev['note']})")
        elif ev["type"] == "token":
            print(ev["text"], end="", flush=True)
        elif ev["type"] == "replace":
            label = {"figure": "corrected - the first version had a figure not found in the sources",
                     "not_in_documents": "the documents don't answer this"}.get(ev.get("reason"), "updated answer")
            print(f"\n\n({label})\n{ev['text']}", end="", flush=True)
        else:
            result = ev["result"]
    print()
    _print_result(result, show_answer=False)
    return result


def _apply_overrides(a):
    for k in ("top_k", "chunk_overlap", "min_score", "embedder", "embed_model", "llm",
              "llm_model", "retriever", "reranker"):
        v = getattr(a, k, None)
        if v is not None:
            SETTINGS[k] = v
    cs = getattr(a, "chunk_size", None)
    if cs is not None and isinstance(cs, str) and "," not in cs:
        SETTINGS["chunk_size"] = int(cs)
    for flag, key, val in (("include_shared", "include_shared", True), ("no_expand", "expand_query", False),
                           ("rewrite", "rewrite_query", True), ("no_tables", "tables", False)):
        if getattr(a, flag, False):
            SETTINGS[key] = val


def main(argv=None):
    ap = argparse.ArgumentParser(description="OSHC Navigator RAG pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, with_provider=True):
        if with_provider:
            p.add_argument("--provider", "-p", default=None, help="medibank | allianz | bupa (omit = all)")
        p.add_argument("--top-k", "-k", type=int, dest="top_k")
        p.add_argument("--chunk-size", dest="chunk_size")
        p.add_argument("--chunk-overlap", type=int, dest="chunk_overlap")
        p.add_argument("--min-score", type=float, dest="min_score")
        p.add_argument("--embedder", choices=["ollama", "st", "tfidf"])
        p.add_argument("--embed-model")
        p.add_argument("--retriever", choices=["hybrid", "dense", "bm25"])
        p.add_argument("--reranker", choices=["none", "cross-encoder"])
        p.add_argument("--llm", choices=["ollama", "none"])
        p.add_argument("--llm-model")
        p.add_argument("--include-shared", action="store_true")
        p.add_argument("--no-expand", action="store_true", help="turn off student->policy term expansion")
        p.add_argument("--rewrite", action="store_true", help="LLM rewrites the question before search")
        p.add_argument("--no-tables", action="store_true", help="don't index tables separately")

    b = sub.add_parser("build", help="build the index")
    common(b, with_provider=False)
    s = sub.add_parser("stats", help="show what's in the index")
    common(s, with_provider=False)
    for name in ("ask", "compare"):
        q = sub.add_parser(name)
        q.add_argument("question")
        common(q)
    c = sub.add_parser("chat")
    common(c)
    cp = sub.add_parser("compare-all", help="same question answered separately for every insurer")
    cp.add_argument("question")
    common(cp, with_provider=False)
    f = sub.add_parser("find", help="keyword search over chunks, for annotating gold_set.csv")
    f.add_argument("phrase")
    common(f)

    a = ap.parse_args(argv)
    _apply_overrides(a)

    if a.cmd == "build":
        sizes = [int(x) for x in str(a.chunk_size).split(",")] if a.chunk_size else [SETTINGS["chunk_size"]]
        for cs in sizes:
            build_index(cs)
        return

    if a.cmd == "stats":
        idx = load_index(auto_build=False)
        print(json.dumps(idx.meta, indent=2))
        per_doc = Counter((c["provider"], c["document"], c.get("kind", "text")) for c in idx.chunks)
        for (p, d, k), n in sorted(per_doc.items()):
            print(f"  {p:<11} {d:<50} {k:<6} {n:>4} chunks")
        lens = [len(c["text"]) for c in idx.chunks]
        print(f"chunk length: mean {np.mean(lens):.0f}, min {min(lens)}, max {max(lens)} chars")
        return

    if a.cmd == "ask":
        _stream_print(a.question, a.provider)
        return

    if a.cmd == "compare":
        if not a.provider:
            raise SystemExit("compare needs --provider")
        _print_result(run_query(a.question, None), "UNFILTERED (all insurers)")
        _print_result(run_query(a.question, a.provider),
                      f"FILTERED ({provider_label(normalise_provider(a.provider))} only)")
        return

    if a.cmd == "compare-all":
        res = compare_providers(a.question)
        if res["refused"]:
            print(res["answer"])
            return
        print(f"\n{a.question}\n")
        for row in res["rows"]:
            src = ", ".join(f"{s['document']} p.{s['page']}" for s in row["sources"]) or "-"
            flag = "" if row["verified"] else "   [check: figure not found in sources]"
            print(f"== {row['provider_name']} ==\n{row['answer']}\n   sources: {src}{flag}\n")
        print(f"({res['latency_s']}s)")
        return

    if a.cmd == "find":
        idx = load_index(auto_build=False)
        prov = normalise_provider(a.provider)
        words = [w.lower() for w in a.phrase.split()]
        n = 0
        for ch in idx.chunks:
            if prov and ch["provider"] != prov:
                continue
            t = ch["text"].lower()
            if all(w in t for w in words):
                n += 1
                i = t.find(words[0])
                snippet = ch["text"][max(0, i - 60): i + 140].replace("\n", " ")
                print(f"{ch['chunk_id']:<45} p.{ch['page']:<4} ...{snippet}...")
        print(f"\n{n} chunk(s) contain all of: {words}")
        return

    if a.cmd == "chat":
        prov = normalise_provider(a.provider)
        print(f"OSHC Navigator - provider: {provider_label(prov) if prov else 'ALL (unfiltered)'}")
        print("Loading models...", end=" ", flush=True)
        print(f"ready ({warmup()}s)")
        help_text = ("Ask a question in plain English.  Commands:  'p bupa' switch insurer  |  'p all' all "
                     "insurers  |  'new' forget the conversation  |  Enter on an empty line to quit")
        print(help_text)
        history: List[dict] = []
        while True:
            try:
                q = input(f"\n[{provider_label(prov) if prov else 'all insurers'}] > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                break
            cmd = re.fullmatch(r"[:/]?(?:p|provider|switch(?: to)?|use)\s+([a-z][a-z ]*)", q, re.I)
            if cmd and (normalise_provider(cmd.group(1)) in PROVIDER_LABELS or normalise_provider(cmd.group(1)) is None):
                prov = normalise_provider(cmd.group(1))
                history = []
                print(f"Now searching: {provider_label(prov) if prov else 'ALL insurers (unfiltered)'}")
                continue
            if re.fullmatch(r"[:/]?(new|clear|reset)", q, re.I):
                history = []
                print("(conversation cleared)")
                continue
            if re.fullmatch(r"[:/]?(help|\?|p|h)", q, re.I) or len(q) < 3:
                print(help_text)
                continue
            if _looks_like_shell(q):
                print("That looks like a Terminal command. This is the OSHC chat - press Enter on an "
                      "empty line to quit first, then run the command in Terminal.")
                continue
            r = _stream_print(q, prov, history=history)
            history += [{"role": "user", "content": q}, {"role": "assistant", "content": r["answer"]}]
            if r.get("switched_provider") and r["provider"]:
                prov = r["provider"]
                print(f"(now searching {provider_label(prov)} for the rest of this chat - "
                      f"type 'p <insurer>' to change)")


if __name__ == "__main__":
    main()
