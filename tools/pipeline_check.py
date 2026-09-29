"""
tools/pipeline_check.py - quick retrieval check for pipeline development.

NOT the project evaluation (that is evaluate.py + gold_set.csv, owned by
Evaluation). This is a small set of student-style questions whose answers were
checked by reading the PDFs, used to see whether a pipeline change helps
before running the full evaluation.

A question passes if the expected answer text appears in a top-k retrieved
chunk ("retrieved") or in what the LLM is shown ("LLM context", which adds
neighbouring chunks). No LLM call is made.

    python tools/pipeline_check.py                 # current settings
    python tools/pipeline_check.py --ablate        # switch each component off in turn
    python tools/pipeline_check.py --answers       # also ask the LLM and check the answers
    python tools/pipeline_check.py --answers --llm-model qwen2.5:3b   # try another model
    python tools/pipeline_check.py --answers --models llama3.2,qwen2.5:3b   # side by side
"""
import argparse
import os
import sys
import re
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rag_pipeline as rp  # noqa: E402

# (question as a student would ask it, provider, strings the answer must contain, where it is)
# "a|b" means either a or b is accepted (a correct answer can be worded more than one way).
# "!regex" means the answer must NOT match it, e.g. a waiting period is not a flat "No".
CHECKS = [
    ("I had asthma before I came to Australia. Can I claim for it?", "allianz", ["12 months|12-month", r"!^\W*No\b"], "policy p.13"),
    # the answer must state the condition it depends on (policy length), not just repeat the word "pregnancy"
    ("My wife is pregnant. Can she give birth on my cover straight away?", "medibank", ["12 months|12-month", "regnancy|2 years|two years"], "cover summary p.3"),
    ("I was seeing a therapist for depression back home. Do I have to wait before I'm covered?", "bupa", ["not enforced|do not have to wait|don't have to wait|no waiting"], "brochure p.3/p.7"),
    ("How much does a script cost me at the chemist?", "medibank", ["$30"], "cover summary p.2"),
    ("How much money do I get back for seeing a psychologist?", "medibank", ["$100"], "member guide p.26"),
    ("What share of the doctor's fee do I get back when I see a GP?", "allianz", ["100%"], "policy p.9"),
    ("I need a crown on my tooth - how long before my extras pays for it?", "bupa", ["12 months|12-month"], "important info p.8"),
    ("If I collapse on the street, will the paramedics' bill be paid?", "allianz", ["100%", "ambulance"], "policy p.10"),
    ("Is there a deadline for getting money back from Medibank?", "medibank", ["within two years|within 2 years|two years of the date|2 years of the date"], "member guide p.29"),
    ("How quickly will I get my money back after I send in a claim?", "allianz", ["10 working days"], "policy p.30"),
    ("What's the most I can get back for medicines in a year?", "medibank", ["$500"], "cover summary p.2"),
    ("Will Bupa pay if a non-urgent ambulance takes me home?", "bupa", ["Emergency|not pay|won't pay|will not"], "brochure p.3"),
    ("Can I see a counsellor and how much is covered?", "medibank", ["$70"], "member guide p.26"),
    ("Do I have to wait before I can go to a GP?", "medibank", ["None|no waiting|No,|No.|do not have to wait|don't have to wait|don't need to wait"], "cover summary p.3"),
]


def _has(text: str, need: str) -> bool:
    if need.startswith("!"):
        return not re.search(need[1:], text, re.I)
    return any(alt.lower() in text.lower() for alt in need.split("|"))


def run(top_k=5, verbose=False, **kw):
    idx = rp.load_index()
    ret = ctx = 0
    for q, p, need, where in CHECKS:
        r = rp.run_query(q, provider=p, top_k=top_k, llm="none", **kw)
        hits = [(idx.chunks[idx._pos[c["chunk_id"]]], c["score"]) for c in r["chunks"]]
        need = [n for n in need if not n.startswith("!")]      # "must not say" applies to answers only
        in_ret = any(all(_has(c["text"], n) for n in need) for c in r["chunks"])
        ctx_text = " ".join(rp.context_texts(hits, idx, rp.SETTINGS["neighbors"]))
        in_ctx = all(_has(ctx_text, n) for n in need)
        ret += in_ret
        ctx += in_ctx
        if verbose and not in_ctx:
            print(f"  MISS  {q}  (answer is in {where})")
    return ret, ctx


def check_answers(top_k=5, quiet=False):
    """Ask the LLM every question. An answer passes if it is not a refusal and
    contains the expected figure(s). Also reports citation and number checks."""
    ok = grounded = verified = 0
    times = []
    for q, p, need, where in CHECKS:
        t0 = time.time()
        r = rp.run_query(q, provider=p, top_k=top_k)
        times.append(time.time() - t0)
        good = not r["refused"] and all(_has(r["answer"], n) for n in need)
        ok += good
        grounded += r["grounded"]
        verified += r["verified"]
        flag = "PASS" if good else "FAIL"
        if not quiet:
            print(f"  {flag}  {q}\n        -> {r['answer'][:220].replace(chr(10), ' ')}")
            if r["unverified_numbers"]:
                print(f"        !! figures not in sources: {r['unverified_numbers']}")
    n = len(CHECKS)
    line = (f"model {rp.SETTINGS['llm_model']:<14}: correct {ok}/{n}   cites a source {grounded}/{n}   "
            f"all figures verified {verified}/{n}   avg {sum(times) / n:.1f}s per answer")
    print("\n" + line)
    return line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--ablate", action="store_true")
    ap.add_argument("--answers", action="store_true", help="also generate and check answers (needs Ollama)")
    ap.add_argument("--llm-model", help="e.g. qwen2.5:3b  (run `ollama pull <model>` first)")
    ap.add_argument("--models", help="comma-separated models to compare, e.g. llama3.2,qwen2.5:3b")
    a = ap.parse_args()
    if a.llm_model:
        rp.SETTINGS["llm_model"] = a.llm_model
    n = len(CHECKS)
    print(f"index: {rp.index_dir_for()}\n")
    r, c = run(a.top_k, verbose=True)
    print(f"\nall components on : retrieved {r}/{n}   LLM context {c}/{n}   (top-{a.top_k})")
    if a.ablate:
        for label, kw in [("retriever = dense", {"retriever": "dense"}),
                          ("retriever = bm25", {"retriever": "bm25"}),
                          ("no query expansion", {"expand": False})]:
            r, c = run(a.top_k, **kw)
            print(f"{label:<19}: retrieved {r}/{n}   LLM context {c}/{n}")
        nb = rp.SETTINGS["neighbors"]
        rp.SETTINGS["neighbors"] = 0
        r, c = run(a.top_k)
        print(f"{'no neighbours':<19}: retrieved {r}/{n}   LLM context {c}/{n}")
        rp.SETTINGS["neighbors"] = nb
        rp.SETTINGS["tables"] = False
        rp._INDEX_CACHE.clear()
        r, c = run(a.top_k)
        print(f"{'no tables':<19}: retrieved {r}/{n}   LLM context {c}/{n}   (builds a second index)")
        rp.SETTINGS["tables"] = True
        rp._INDEX_CACHE.clear()
    if a.models:
        summary = []
        for m in [x.strip() for x in a.models.split(",") if x.strip()]:
            rp.SETTINGS["llm_model"] = m
            print(f"\n=== {m} (first answer is slow while the model loads) ===")
            summary.append(check_answers(a.top_k))
        print("\nSUMMARY\n" + "\n".join(summary))
    elif a.answers:
        print("\nChecking answers (the first one is slow while the model loads)...")
        check_answers(a.top_k)


if __name__ == "__main__":
    main()
