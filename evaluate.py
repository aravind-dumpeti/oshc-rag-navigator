"""
evaluate.py - evaluation harness for the OSHC RAG project.

Runs the gold-standard question set through the pipeline twice (unfiltered and
provider-filtered), scores both, and writes a comparison table.

Usage:
    python evaluate.py --gold gold_set.csv
    python evaluate.py --gold gold_set.csv --top-k 3
    python evaluate.py --gold gold_set.csv --ablate          # sweeps top-k

Outputs:
    results/raw_<mode>.json   every question, every retrieved chunk
    results/metrics.csv       the comparison table for the report
    results/metrics.md        same table, markdown, paste-ready
"""

import argparse
import csv
import json
import os
from dataclasses import asdict, dataclass
from typing import List, Optional

import pipeline_adapter as pipe


RESULTS_DIR = "results"


# --------------------------------------------------------------------------
# Gold set
# --------------------------------------------------------------------------

@dataclass
class GoldItem:
    qid: str
    question: str
    provider: str              # which provider this question is about
    answerable: bool           # False = documents genuinely cannot answer it
    reference_chunk_ids: List[str]   # chunk ids that SHOULD be retrieved
    reference_pages: List[int]       # page numbers that contain the answer
    expected_answer: str             # short ground-truth answer, for human check
    category: str                    # normal | unanswerable | cross_provider


def load_gold(path: str) -> List[GoldItem]:
    items = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row.get("qid") or row["qid"].startswith("#"):
                continue
            items.append(GoldItem(
                qid=row["qid"].strip(),
                question=row["question"].strip(),
                provider=row["provider"].strip().lower(),
                answerable=row["answerable"].strip().lower() in ("true", "yes", "1"),
                reference_chunk_ids=[c.strip() for c in row.get("reference_chunk_ids", "").split(";") if c.strip()],
                reference_pages=[int(p) for p in row.get("reference_pages", "").split(";") if p.strip().isdigit()],
                expected_answer=row.get("expected_answer", "").strip(),
                category=row.get("category", "normal").strip().lower(),
            ))
    if not items:
        raise SystemExit(f"No rows loaded from {path}. Check the file has content.")
    return items


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

@dataclass
class QuestionResult:
    qid: str
    question: str
    category: str
    provider_asked: Optional[str]
    answer: str
    refused: bool
    retrieved_chunk_ids: List[str]
    retrieved_providers: List[str]
    retrieved_pages: List[int]
    hit: bool                  # was a reference chunk retrieved?
    page_hit: bool             # was a reference page retrieved? (looser)
    correct_refusal: Optional[bool]   # only meaningful for unanswerable items
    provider_leak: bool        # did a wrong provider's chunk come back?


def score_one(item: GoldItem, resp: pipe.PipelineResponse,
              provider_asked: Optional[str]) -> QuestionResult:
    ret_ids = [c.chunk_id for c in resp.retrieved]
    ret_provs = [c.provider for c in resp.retrieved]
    ret_pages = [c.page for c in resp.retrieved]

    hit = any(cid in ret_ids for cid in item.reference_chunk_ids)
    page_hit = any(p in ret_pages for p in item.reference_pages)

    # Refusal is only "correct" when the question genuinely has no answer.
    if item.answerable:
        correct_refusal = None if not resp.refused else False
    else:
        correct_refusal = resp.refused

    # Provider leakage: any retrieved chunk from a provider other than the
    # one the question is about. This is the failure mode the whole project
    # exists to fix, so it gets its own metric.
    leak = any(p != item.provider for p in ret_provs)

    return QuestionResult(
        qid=item.qid, question=item.question, category=item.category,
        provider_asked=provider_asked, answer=resp.answer, refused=resp.refused,
        retrieved_chunk_ids=ret_ids, retrieved_providers=ret_provs,
        retrieved_pages=ret_pages, hit=hit, page_hit=page_hit,
        correct_refusal=correct_refusal, provider_leak=leak,
    )


def aggregate(results: List[QuestionResult], label: str) -> dict:
    n = len(results)
    answerable = [r for r in results if r.category != "unanswerable"]
    unanswerable = [r for r in results if r.category == "unanswerable"]
    cross = [r for r in results if r.category == "cross_provider"]

    def pct(x, total):
        return round(100.0 * x / total, 1) if total else 0.0

    answered = [r for r in results if not r.refused]

    m = {
        "mode": label,
        "questions": n,
        "answer_rate_%": pct(len(answered), n),
        "unanswered_rate_%": pct(n - len(answered), n),
        "retrieval_hit_rate_%": pct(sum(r.hit for r in answerable), len(answerable)),
        "page_hit_rate_%": pct(sum(r.page_hit for r in answerable), len(answerable)),
        "correct_refusal_rate_%": pct(sum(1 for r in unanswerable if r.correct_refusal),
                                      len(unanswerable)),
        "hallucination_risk_%": pct(sum(1 for r in unanswerable if not r.refused),
                                    len(unanswerable)),
        "provider_leak_rate_%": pct(sum(r.provider_leak for r in results), n),
        "cross_provider_hit_%": pct(sum(r.hit for r in cross), len(cross)),
    }
    return m


# --------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------

def run_mode(gold: List[GoldItem], filtered: bool, top_k: int) -> List[QuestionResult]:
    out = []
    for item in gold:
        provider_asked = item.provider if filtered else None
        resp = pipe.query(item.question, provider=provider_asked, top_k=top_k)
        out.append(score_one(item, resp, provider_asked))
    return out


def save_raw(results: List[QuestionResult], label: str):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"raw_{label}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    return path


def write_tables(rows: List[dict]):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    cols = list(rows[0].keys())

    with open(os.path.join(RESULTS_DIR, "metrics.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    md = "\n".join(lines)
    with open(os.path.join(RESULTS_DIR, "metrics.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")
    return md


def failure_report(results: List[QuestionResult], label: str, limit: int = 10):
    """The questions that failed. This is what you take to the data and pipeline
    leads — most failures are fixable, and knowing which ones is the point."""
    fails = [r for r in results
             if (r.category != "unanswerable" and not r.hit)
             or (r.category == "unanswerable" and not r.refused)]
    print(f"\n--- Failures in {label} ({len(fails)} of {len(results)}) ---")
    for r in fails[:limit]:
        reason = "missed retrieval" if r.category != "unanswerable" else "should have refused"
        print(f"  {r.qid}  [{reason}]  {r.question[:60]}")
    if len(fails) > limit:
        print(f"  ... and {len(fails) - limit} more (see results/raw_{label}.json)")


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="gold_set.csv")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--ablate", action="store_true",
                    help="sweep top-k values instead of a single run")
    args = ap.parse_args()

    gold = load_gold(args.gold)
    print(f"Loaded {len(gold)} gold questions from {args.gold}")
    by_cat = {}
    for g in gold:
        by_cat[g.category] = by_cat.get(g.category, 0) + 1
    print("  breakdown:", ", ".join(f"{k}={v}" for k, v in sorted(by_cat.items())))

    rows = []

    if args.ablate:
        for k in (3, 5, 8):
            for filtered in (False, True):
                label = f"{'filtered' if filtered else 'unfiltered'}_k{k}"
                res = run_mode(gold, filtered, k)
                save_raw(res, label)
                rows.append(aggregate(res, label))
    else:
        for filtered in (False, True):
            label = "filtered" if filtered else "unfiltered"
            res = run_mode(gold, filtered, args.top_k)
            save_raw(res, label)
            rows.append(aggregate(res, label))
            failure_report(res, label)

    md = write_tables(rows)
    print("\n" + md)
    print(f"\nWritten to {RESULTS_DIR}/metrics.csv and {RESULTS_DIR}/metrics.md")

    # The headline number for the report
    if len(rows) >= 2:
        unf = next((r for r in rows if r["mode"].startswith("unfiltered")), None)
        fil = next((r for r in rows if r["mode"].startswith("filtered")), None)
        if unf and fil:
            delta = round(fil["retrieval_hit_rate_%"] - unf["retrieval_hit_rate_%"], 1)
            print(f"\nHEADLINE: provider filtering changed retrieval hit rate by "
                  f"{delta:+} percentage points "
                  f"({unf['retrieval_hit_rate_%']}% -> {fil['retrieval_hit_rate_%']}%)")


if __name__ == "__main__":
    main()
