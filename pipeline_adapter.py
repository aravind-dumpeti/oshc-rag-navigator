"""
pipeline_adapter.py — the seam between evaluation and the pipeline.

OWNER: shared. Evaluation owns the data shapes below; Pipeline owns query().

Wired to the real rag_pipeline. Falls back to a mock when the index hasn't
been built yet, so evaluation work is never blocked waiting on the pipeline.
"""

from dataclasses import dataclass, field
from typing import List, Optional
import os
import random


@dataclass
class RetrievedChunk:
    chunk_id: str
    provider: str
    document: str
    page: int
    text: str
    score: float = 0.0


@dataclass
class PipelineResponse:
    answer: str
    retrieved: List[RetrievedChunk] = field(default_factory=list)
    refused: bool = False


def _index_ready() -> bool:
    try:
        import rag_pipeline as rp
        return os.path.exists(rp.INDEX_PATH) and os.path.exists(rp.CHUNKS_PATH)
    except Exception:
        return False


def query(question: str, provider: Optional[str] = None, top_k: int = 5,
          chunk_size: Optional[int] = None) -> PipelineResponse:
    """provider=None -> unfiltered baseline. provider set -> our intervention."""
    if not _index_ready():
        return _mock_query(question, provider, top_k)

    import rag_pipeline as rp
    r = rp.run_query(question, provider=provider, top_k=top_k, chunk_size=chunk_size)
    return PipelineResponse(
        answer=r["answer"],
        retrieved=[RetrievedChunk(**c) for c in r["chunks"]],
        refused=r["refused"],
    )


# --- mock fallback, used only until the index exists -----------------------

_MOCK_PROVIDERS = ["medibank", "allianz", "bupa"]


def _mock_query(question, provider, top_k):
    rng = random.Random(hash(question) & 0xFFFF)
    pool = [provider] if provider else _MOCK_PROVIDERS
    chunks = []
    for i in range(top_k):
        p = rng.choice(pool)
        chunks.append(RetrievedChunk(
            chunk_id=f"{p}_p{rng.randint(1, 40):03d}_c{i}", provider=p,
            document=f"{p}_mock.pdf", page=rng.randint(1, 40),
            text="[mock]", score=1.0 - i * .1))
    refused = rng.random() < (.25 if provider is None else .10)
    return PipelineResponse(
        answer="I could not find this in the policy documents." if refused
        else f"[mock answer for '{question[:40]}']",
        retrieved=chunks, refused=refused)
