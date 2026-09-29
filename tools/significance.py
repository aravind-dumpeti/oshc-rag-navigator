"""
tools/significance.py - is the filtered-vs-unfiltered difference real, or luck?

Reads the per-question results that evaluate.py already writes
(results/raw_unfiltered.json and results/raw_filtered.json) and, for each
metric, reports both rates, the difference with a 95% bootstrap confidence
interval, and an exact McNemar test on the paired questions.

McNemar is the right test here: both systems answer the SAME questions, so
only the questions where they disagree carry information ("filtered got it,
unfiltered missed it" vs the reverse).

It does not change evaluate.py or its outputs.

    python evaluate.py --gold gold_set.csv          # writes results/raw_*.json
    python tools/significance.py                    # filtered vs unfiltered
    python tools/significance.py --a raw_unfiltered_k3.json --b raw_filtered_k3.json
    python tools/significance.py --by-category      # also split by question category

Writes results/significance.md (paste-ready table) as well as printing it.
"""
import argparse
import json
import math
import os
import random
import re

RESULTS = "results"

# metric name -> (field in raw json, which questions it applies to, higher is better?)
METRICS = [
    ("retrieval hit", "hit", "answerable", True),
    ("page hit", "page_hit", "answerable", True),
    ("correct refusal", "correct_refusal", "unanswerable", True),
    ("provider leak", "provider_leak", "all", False),
    ("answered", "refused", "answerable", None),     # shown for context; value inverted below
]


def load(name):
    path = name if os.path.exists(name) else os.path.join(RESULTS, name)
    with open(path, encoding="utf-8") as f:
        return {r["qid"]: r for r in json.load(f)}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value. b = only A correct, c = only B correct."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def bootstrap_ci(xa, xb, reps=5000, seed=42):
    """95% CI for mean(xb) - mean(xa), resampling questions (keeps the pairing)."""
    rng = random.Random(seed)
    n = len(xa)
    diffs = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(xb[i] - xa[i] for i in idx) / n)
    diffs.sort()
    return diffs[int(0.025 * reps)], diffs[int(0.975 * reps) - 1]


def value(row, field):
    v = row.get(field)
    if field == "refused":
        return 0 if v else 1          # "answered"
    return 1 if v else 0


def applies(row, scope):
    unans = row.get("category") == "unanswerable"
    return scope == "all" or (scope == "unanswerable") == unans


def compare(A, B, label_a, label_b, qids=None):
    shared = sorted(set(A) & set(B) if qids is None else set(qids))
    lines = [f"| metric | n | {label_a} | {label_b} | difference (95% CI) | McNemar p |",
             "|---|---|---|---|---|---|"]
    for name, field, scope, higher in METRICS:
        qs = [q for q in shared if applies(A[q], scope)]
        if not qs:
            continue
        xa = [value(A[q], field) for q in qs]
        xb = [value(B[q], field) for q in qs]
        n = len(qs)
        ra, rb = 100 * sum(xa) / n, 100 * sum(xb) / n
        lo, hi = bootstrap_ci(xa, xb)
        b = sum(1 for a, c in zip(xa, xb) if a == 1 and c == 0)
        c = sum(1 for a, c in zip(xa, xb) if a == 0 and c == 1)
        p = mcnemar_exact(b, c)
        star = " *" if p < 0.05 else ""
        lines.append(f"| {name} | {n} | {ra:.1f}% | {rb:.1f}% | {rb - ra:+.1f} pp "
                     f"({100 * lo:+.1f}, {100 * hi:+.1f}) | {p:.4f}{star} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="raw_unfiltered.json", help="baseline results")
    ap.add_argument("--b", default="raw_filtered.json", help="system results")
    ap.add_argument("--by-category", action="store_true")
    args = ap.parse_args()

    A, B = load(args.a), load(args.b)
    for name, R in ((args.a, A), (args.b, B)):
        # the mock in pipeline_adapter answers "[mock answer for ...]" and uses ids like "bupa_p012_c0"
        mock = sum(1 for r in R.values()
                   if str(r.get("answer", "")).startswith("[mock")
                   or any(re.fullmatch(r"[a-z]+_p\d{3}_c\d", str(c)) for c in r.get("retrieved_chunk_ids", [])))
        if mock:
            raise SystemExit(
                f"{name}: {mock} questions were answered by the MOCK pipeline, not the real one.\n"
                f"pipeline_adapter falls back to the mock when the index is missing. Run\n"
                f"    python rag_pipeline.py build\nthen re-run evaluate.py. These numbers are not real.")
    la = os.path.basename(args.a).replace("raw_", "").replace(".json", "")
    lb = os.path.basename(args.b).replace("raw_", "").replace(".json", "")
    out = [f"## {lb} vs {la} ({len(set(A) & set(B))} paired questions)\n", compare(A, B, la, lb)]
    if args.by_category:
        cats = sorted({r.get("category", "?") for r in A.values()})
        for cat in cats:
            qids = [q for q in set(A) & set(B) if A[q].get("category") == cat]
            out += [f"\n### category: {cat} ({len(qids)} questions)\n", compare(A, B, la, lb, qids)]
    out.append("\n`*` = p < 0.05 (exact McNemar test on paired questions). "
               "pp = percentage points. For provider leak, lower is better.")
    text = "\n".join(out)
    print(text)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "significance.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\nWritten to {RESULTS}/significance.md")


if __name__ == "__main__":
    main()
