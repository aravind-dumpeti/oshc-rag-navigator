"""
tools/export_answers.py - every gold-set question answered by the real pipeline,
filtered and unfiltered, in one spreadsheet ready for human grading.

Milestone 1 promised "human correctness" and a "manual supported-claim check".
This makes them quick: open results/answers_for_grading.csv in Excel or Google
Sheets, and for each row fill in the three empty columns:

    correct        Y / N / partial   is the answer right for the student's insurer?
    faithful       Y / N             is every claim backed by the cited pages?
    notes          free text

Filled in automatically (no judgement needed):
    right_insurer  Y if every cited source is from the student's insurer (or the
                   government), N if the answer drew on another insurer - the
                   attribution metric, measured on the answers themselves
    verified       every $ / % / number in the answer appears in its sources

Grade the two modes without looking at the "mode" column first (sort by qid)
to keep the grading blind. Then summarise with:
    python tools/export_answers.py --summarise results/answers_for_grading.csv

Run:
    python rag_pipeline.py build
    python tools/export_answers.py                # ~40 questions x 2 modes, a few minutes
    python tools/export_answers.py --limit 5      # quick try
"""
import argparse
import csv
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rag_pipeline as rp  # noqa: E402

OUT = os.path.join("results", "answers_for_grading.csv")
COLS = ["qid", "category", "insurer", "mode", "question", "answer", "sources", "refused",
        "right_insurer", "verified", "unverified_numbers", "seconds",
        "correct", "faithful", "notes"]


def export(gold: str, limit: int = 0, top_k: int = 5):
    with open(gold, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("qid") and not r["qid"].startswith("#")]
    if limit:
        rows = rows[:limit]
    out = []
    for i, g in enumerate(rows, 1):
        prov = rp.normalise_provider(g["provider"])
        for mode, p in (("unfiltered", None), ("filtered", prov)):
            t0 = time.time()
            r = rp.run_query(g["question"], provider=p, top_k=top_k)
            cited = {s["provider"] for s in r["sources"]}
            ok_insurer = cited <= ({prov} | rp.SHARED_PROVIDERS)
            out.append({
                "qid": g["qid"], "category": g.get("category", ""), "insurer": prov, "mode": mode,
                "question": g["question"], "answer": r["answer"],
                "sources": "; ".join(f"{rp.provider_label(s['provider'])}: {s['document']} p.{s['page']}"
                                     for s in r["sources"]),
                "refused": "Y" if r["refused"] else "N",
                "right_insurer": "" if r["refused"] or not cited else ("Y" if ok_insurer else "N"),
                "verified": "Y" if r["verified"] else "N",
                "unverified_numbers": ", ".join(r["unverified_numbers"]),
                "seconds": round(time.time() - t0, 1),
                "correct": "", "faithful": "", "notes": "",
            })
        print(f"  {i}/{len(rows)} {g['qid']}", flush=True)
    random.Random(7).shuffle(out)          # mix modes so grading is closer to blind
    out.sort(key=lambda r: r["qid"])
    os.makedirs("results", exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(out)
    print(f"\nWrote {len(out)} rows to {OUT}")
    summarise(OUT)


def summarise(path: str):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"\n| mode | answers | refused | right insurer (of answered) | figures verified | "
          f"graded correct | graded faithful |")
    print("|---|---|---|---|---|---|---|")
    for mode in ("unfiltered", "filtered"):
        rs = [r for r in rows if r["mode"] == mode]
        ans = [r for r in rs if r["refused"] == "N"]
        ri = [r for r in ans if r["right_insurer"] in ("Y", "N")]

        def pct(sub, tot):
            return f"{100 * len(sub) / len(tot):.0f}% ({len(sub)}/{len(tot)})" if tot else "-"
        graded_c = [r for r in rs if r["correct"].strip()]
        graded_f = [r for r in rs if r["faithful"].strip()]
        print(f"| {mode} | {len(rs)} | {pct([r for r in rs if r['refused'] == 'Y'], rs)} | "
              f"{pct([r for r in ri if r['right_insurer'] == 'Y'], ri)} | "
              f"{pct([r for r in ans if r['verified'] == 'Y'], ans)} | "
              f"{pct([r for r in graded_c if r['correct'].strip().upper().startswith('Y')], graded_c)} | "
              f"{pct([r for r in graded_f if r['faithful'].strip().upper().startswith('Y')], graded_f)} |")
    print("\n(graded columns count only rows someone has filled in)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="gold_set.csv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--summarise", metavar="CSV", help="only summarise an already graded file")
    a = ap.parse_args()
    if a.summarise:
        summarise(a.summarise)
    else:
        export(a.gold, a.limit, a.top_k)


if __name__ == "__main__":
    main()
