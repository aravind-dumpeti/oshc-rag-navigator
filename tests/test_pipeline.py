"""
Run:  python -m pytest tests -q

Uses the tf-idf embedder and a fake LLM so the tests run anywhere, without
Ollama. They check the things the rest of the team relies on.
"""
import importlib
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.fixture_docs import make_corpus  # noqa: E402


@pytest.fixture()
def rp(tmp_path, monkeypatch):
    raw = make_corpus(str(tmp_path))
    monkeypatch.setenv("OSHC_RAW_DIR", raw)
    monkeypatch.setenv("OSHC_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("OSHC_CHUNKS_DIR", str(tmp_path / "nochunks"))
    monkeypatch.setenv("OSHC_EMBEDDER", "tfidf")
    monkeypatch.setenv("OSHC_CHUNK_SIZE", "200")
    monkeypatch.setenv("OSHC_LLM", "ollama")          # fake_generate stands in below
    monkeypatch.setenv("OSHC_MIN_SCORE", "0")
    import rag_pipeline
    mod = importlib.reload(rag_pipeline)

    def fake_generate(messages):
        user = messages[-1]["content"]
        if "dentist in Perth cost" in user:
            return mod.REFUSAL_TEXT
        return "Fake answer [1]."
    monkeypatch.setattr(mod, "generate", fake_generate)
    monkeypatch.setattr(mod, "generate_stream", lambda m: iter([fake_generate(m)[:5], fake_generate(m)[5:]]))
    mod.build_index(verbose=False)
    return mod


def test_chunks_have_labels_and_clean_text(rp):
    idx = rp.load_index()
    assert {c["provider"] for c in idx.chunks} == {"medibank", "allianz", "bupa", "government"}
    for c in idx.chunks:
        assert c["page"] >= 1 and c["document"].endswith(".pdf")
        if c["provider"] != "government":      # 1-page doc: a header can't be detected as repeated
            assert "CONFIDENTIAL HEADER" not in c["text"], "header not stripped"
        assert "Page 1 of" not in c["text"], "footer not stripped"
    # page labels are right: the waiting-period text is on page 2 of every doc
    wp = [c for c in idx.chunks if "Waiting periods" in c["text"] and c["provider"] != "government"]
    assert wp and all(c["page"] == 2 for c in wp)


def test_filtered_never_leaks(rp):
    for p in ("medibank", "allianz", "bupa"):
        r = rp.run_query("What is the waiting period for pre-existing conditions?", provider=p, top_k=5)
        assert r["chunks"] and all(c["provider"] == p for c in r["chunks"])


def test_unfiltered_mixes_providers(rp):
    r = rp.run_query("What is the waiting period for pre-existing conditions?", top_k=5)
    assert len({c["provider"] for c in r["chunks"]}) > 1


def test_filtered_gets_the_right_page(rp):
    r = rp.run_query("waiting period pre-existing conditions", provider="bupa", top_k=1)
    assert r["chunks"][0]["page"] == 2 and r["chunks"][0]["provider"] == "bupa"


def test_provider_aliases(rp):
    r = rp.run_query("ambulance", provider="Allianz Care", top_k=2)
    assert r["provider"] == "allianz"
    assert rp.run_query("ambulance", provider="all")["provider"] is None


def test_refusal_detected(rp):
    r = rp.run_query("How much will a dentist in Perth cost tomorrow?", provider="bupa")
    assert r["refused"] and r["refusal_reason"] == "model_declined"


def test_min_score_threshold_refuses(rp):
    r = rp.run_query("zzzz qqqq unrelated words", provider="bupa", min_score=0.2)
    assert r["refused"] and r["refusal_reason"] == "low_retrieval_score"


def test_settings_are_adjustable(rp):
    assert len(rp.run_query("ambulance", top_k=2)["chunks"]) == 2
    small = rp.run_query("ambulance", chunk_size=120)      # builds a second index
    assert small["settings"]["chunk_size"] == 120
    assert len(rp.load_index(120).chunks) > len(rp.load_index(200).chunks)


def test_output_matches_adapter(rp, monkeypatch):
    import pipeline_adapter as pa
    importlib.reload(pa)
    monkeypatch.setattr(pa, "_index_ready", lambda: True)
    resp = pa.query("ambulance", provider="bupa", top_k=3)
    assert isinstance(resp, pa.PipelineResponse)
    assert all(isinstance(c, pa.RetrievedChunk) and c.provider == "bupa" for c in resp.retrieved)


# ---------------------------------------------------------------- v2 features

def test_table_rows_keep_label_next_to_value():
    import rag_pipeline as rp
    title, lines = rp.table_to_lines([
        ["Extras cover", "Waiting period"],
        ["Major dental", "12 months"],
        ["Optical", "6 months"],
        [None, None],
    ])
    assert title == "Extras cover | Waiting period"
    assert lines == ["Major dental - Waiting period: 12 months", "Optical - Waiting period: 6 months"]
    assert rp.table_to_lines([["only one column"], ["x"]]) == ("", [])


def test_query_expansion_maps_student_words():
    import rag_pipeline as rp
    q = rp.expand_query("How much is a script at the chemist?")
    assert "prescription" in q and q.startswith("How much is a script")
    assert rp.expand_query("zzz") == "zzz"


def test_parse_citations():
    import rag_pipeline as rp
    assert rp.parse_citations("Covered [1]. Also [2][3] and [2, 4] and [9].", 5) == [1, 2, 3, 4]
    assert rp.parse_citations("Covered [1-3].", 5) == [1, 2, 3]
    assert rp.parse_citations("No cites.", 5) == []


def test_sources_and_grounding(rp, monkeypatch):
    monkeypatch.setitem(rp.SETTINGS, "strict_grounding", False)   # tests the flags themselves
    r = rp.run_query("ambulance", provider="bupa", top_k=3)
    assert r["citations"] == [1] and r["grounded"]
    assert r["sources"][0]["chunk_id"] == r["chunks"][0]["chunk_id"]
    monkeypatch.setattr(rp, "generate", lambda m: "It is covered.")
    r = rp.run_query("ambulance", provider="bupa", top_k=3)
    assert not r["grounded"] and r["sources"] == []


def test_provider_mismatch_note_and_detection(rp):
    r = rp.run_query("Does Medibank cover ambulance?", provider="bupa")
    assert r["note"] and "Medibank" in r["note"] and r["provider"] == "bupa"
    r = rp.answer("Does Allianz cover ambulance?")
    assert r["provider"] == "allianz" and all(c["provider"] in ("allianz", "government") for c in r["chunks"])
    # the evaluation baseline must stay unfiltered even if the question names an insurer
    r = rp.run_query("Does Allianz cover ambulance?")
    assert r["provider"] is None


def test_all_retrievers_respect_filter(rp):
    for ret in ("hybrid", "dense", "bm25"):
        r = rp.run_query("waiting period pre-existing", provider="medibank", top_k=4, retriever=ret)
        assert len(r["chunks"]) == 4 and all(c["provider"] == "medibank" for c in r["chunks"])


def test_neighbour_context(rp):
    idx = rp.load_index()
    first = next(c for c in idx.chunks if c["provider"] == "bupa" and c["page"] == 1)
    nxt = idx.following(first)
    assert nxt and nxt[0]["document"] == first["document"]
    text = rp.context_texts([(first, 0.0)], idx, 1)[0]
    assert first["text"] in text and len(text) > len(first["text"])


# ---------------------------------------------------------------- v3 features

def test_verify_numbers():
    import rag_pipeline as rp
    ev = ["Member contribution $30 per item. Annual limit $500. Waiting period 12 months. 85% of the MBS fee."]
    assert rp.verify_numbers("You pay $30 [1] up to $500 a year [1].", ev) == []
    assert rp.verify_numbers("You pay $50 per script [1].", ev) == ["$50"]
    assert rp.verify_numbers("The waiting period is twelve months [1].", ev) == []
    assert rp.verify_numbers("We cover 85% [1].", ev) == []
    assert rp.verify_numbers("We cover 90% [1].", ev) == ["90%"]
    assert rp.verify_numbers("Effective May 2026 [1].", ev) == []       # years are ignored


def test_verified_flag(rp, monkeypatch):
    monkeypatch.setitem(rp.SETTINGS, "strict_grounding", False)   # tests the flags themselves
    r = rp.run_query("ambulance", provider="bupa", top_k=3)
    assert r["verified"] and r["unverified_numbers"] == []
    monkeypatch.setattr(rp, "generate", lambda m: "It costs $999 [1].")
    r = rp.run_query("ambulance", provider="bupa", top_k=3)
    assert not r["verified"] and r["unverified_numbers"] == ["$999"]


def test_dedupe_drops_near_copies(rp):
    idx = rp.load_index()
    c = idx.chunks[0]
    kept = idx.dedupe([(c, 0.9), (c, 0.8), (idx.chunks[5], 0.7)], 0.95)
    assert [k[0]["chunk_id"] for k in kept] == [c["chunk_id"], idx.chunks[5]["chunk_id"]]


def test_context_cap(rp):
    idx = rp.load_index()
    hits = [(c, 0.0) for c in idx.chunks[:3]]
    small = rp.context_texts(hits, idx, 1, max_chars=1)
    assert small == [c["text"] for c, _ in hits]        # budget spent: no neighbours added
    big = rp.context_texts(hits, idx, 1, max_chars=100000)
    assert sum(map(len, big)) >= sum(map(len, small))


def test_stream_events(rp):
    evs = list(rp.stream_query("ambulance", provider="bupa", top_k=3))
    assert evs[0]["type"] == "sources" and len(evs[0]["chunks"]) == 3
    assert [e["type"] for e in evs[1:-1]] == ["token", "token"]
    assert "".join(e["text"] for e in evs[1:-1]) == "Fake answer [1]."
    done = evs[-1]
    assert done["type"] == "done" and done["result"]["citations"] == [1]


def test_follow_up_uses_history(rp, monkeypatch):
    seen = {}

    def fake(messages):
        if "Standalone question" in messages[-1]["content"]:
            return "What is the waiting period for pregnancy with Bupa?"
        seen.setdefault("q", messages[-1]["content"])
        return "12 months [1]."
    monkeypatch.setattr(rp, "generate", fake)
    hist = [{"role": "user", "content": "What are the waiting periods?"},
            {"role": "assistant", "content": "..."}]
    r = rp.run_query("what about pregnancy?", provider="bupa", history=hist)
    assert r["standalone_question"] == "What is the waiting period for pregnancy with Bupa?"
    assert "pregnancy with Bupa" in seen["q"]
    # no history -> question untouched (evaluation path)
    assert rp.run_query("what about pregnancy?", provider="bupa")["standalone_question"] is None


def test_api(rp):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    import api
    importlib.reload(api)
    client = TestClient(api.app)
    assert {p["id"] for p in client.get("/providers").json()} == {"allianz", "bupa", "medibank"}
    r = client.post("/ask", json={"question": "Is ambulance covered?", "provider": "bupa"}).json()
    assert r["answer"] == "Fake answer [1]." and r["sources"][0]["provider"] == "bupa" and "chunks" not in r
    assert client.post("/ask", json={"question": "x?", "provider": "nosuch"}).status_code == 400
    body = client.post("/ask/stream", json={"question": "Is ambulance covered?", "provider": "bupa"}).text
    assert body.index("event: sources") < body.index("event: token") < body.index("event: done")


# ---------------------------------------------------------------- v3.1 fixes

def test_recommendation_guard(rp, monkeypatch):
    called = []
    monkeypatch.setattr(rp, "generate", lambda m: called.append(1) or "x")
    for q in ("Which provider is best for a 1 year course student?", "which is cheaper, bupa or allianz",
              "Should I choose Medibank?", "Which insurer should I pick?"):
        r = rp.run_query(q, provider="allianz")
        assert r["refused"] and r["refusal_reason"] == "recommendation_request", q
        assert "can't recommend" in r["answer"]
    assert not called                                   # the LLM is never asked
    assert not rp.is_recommendation_request("Is ambulance covered?")
    assert not rp.is_recommendation_request("What is the waiting period for pregnancy?")


def test_typos_and_medicare(rp):
    assert rp.providers_mentioned("does medibnk cover it") == ["medibank"]
    assert rp.providers_mentioned("alianz ambulance") == ["allianz"]
    assert rp.providers_mentioned("is medicare the same") == []
    assert rp.providers_mentioned("prescription medicines") == []
    r = rp.run_query("I want to choose medicare, does it cover skin allergy?", provider="allianz")
    assert r["note"] and "Medicare is Australia's public health system" in r["note"]


def test_repair_fixes_wrong_figure(rp, monkeypatch):
    replies = iter(["It costs $999 [1].", "Ambulance is covered [1]."])
    monkeypatch.setattr(rp, "generate", lambda m: next(replies))
    r = rp.run_query("ambulance", provider="bupa", top_k=3)
    assert r["answer"] == "Ambulance is covered [1]." and r["repaired_from"] == "It costs $999 [1]."
    assert r["verified"]


def test_repair_kept_only_if_better(rp, monkeypatch):
    monkeypatch.setitem(rp.SETTINGS, "strict_grounding", False)   # tests the flags themselves
    replies = iter(["It costs $999 [1].", "It costs $777 and $888 [1]."])
    monkeypatch.setattr(rp, "generate", lambda m: next(replies))
    r = rp.run_query("ambulance", provider="bupa", top_k=3)
    assert r["answer"] == "It costs $999 [1]." and "repaired_from" not in r


def test_stream_replace_event(rp, monkeypatch):
    monkeypatch.setattr(rp, "generate_stream", lambda m: iter(["It costs ", "$999 [1]."]))
    monkeypatch.setattr(rp, "generate", lambda m: "Ambulance is covered [1].")
    evs = list(rp.stream_query("ambulance", provider="bupa", top_k=3))
    kinds = [e["type"] for e in evs]
    assert kinds[-2:] == ["replace", "done"] and evs[-1]["result"]["answer"] == "Ambulance is covered [1]."


# ---------------------------------------------------------------- v3.2 fixes

def test_answer_switches_to_named_insurer(rp):
    r = rp.answer("I am a member of Bupa, can I claim for medicine?", provider="allianz")
    assert r["provider"] == "bupa" and r["switched_provider"]
    assert all(c["provider"] in ("bupa", "government") for c in r["chunks"])
    assert "instead of Allianz Care" in r["note"]
    # evaluation path (run_query) never switches
    r = rp.run_query("I am a member of Bupa, can I claim for medicine?", provider="allianz")
    assert r["provider"] == "allianz" and not r["switched_provider"]
    # two insurers named -> no guessing, keep the selection
    r = rp.answer("Does Bupa cover this like Medibank does?", provider="allianz")
    assert r["provider"] == "allianz" and not r["switched_provider"]


def test_shell_lines_detected():
    import rag_pipeline as rp
    for line in ('cd "/Users/nani/Desktop"', "pip install -r requirements.txt", "conda activate oshc",
                 "rm -rf oshc-rag-navigator-main", "python rag_pipeline.py build"):
        assert rp._looks_like_shell(line), line
    for q in ("Is physio covered?", "can I claim for medicine", "python class fees covered?"[7:]):
        assert not rp._looks_like_shell(q), q


# ---------------------------------------------------------------- v3.3

def test_single_title_tables_read_as_sentences():
    import rag_pipeline as rp
    title, lines = rp.table_to_lines([["Waiting periods", ""], ["None", "GP consultations."],
                                      ["", "Ambulance services."], ["12 months", "Pregnancy (under 2 years)"]])
    assert lines == ["Waiting periods: None for GP consultations.", "Waiting periods: None for Ambulance services.",
                     "Waiting periods: 12 months for Pregnancy (under 2 years)"]
    title, lines = rp.table_to_lines([["For eligible prescription medicines", ""], ["Member contribution", "$30"]])
    assert lines == ["For eligible prescription medicines: Member contribution - $30"]


def test_wrong_citation_number_is_corrected(rp):
    ctx = rp.retrieve("waiting period pre-existing conditions", provider=None, top_k=5)
    # pick a figure that is in passage k but not in passage 1, then cite passage 1
    k, fig = next((j, n) for j, t in enumerate(ctx["texts"][1:], 2)
                  for n in rp._numbers(t) if n not in rp._numbers(ctx["texts"][0]))
    r = rp.finish(ctx, f"The figure is {fig} [1].")
    assert k in r["citations"] and k in r["citations_added"] and r["verified"]


def test_compare_providers(rp):
    res = rp.compare_providers("Is ambulance covered?")
    assert [row["provider"] for row in res["rows"]] == ["allianz", "bupa", "medibank"]
    for row in res["rows"]:
        assert all(s["provider"] == row["provider"] for s in row["sources"])
    assert rp.compare_providers("Which insurer is best?")["refused"]


def test_api_compare_and_documents(rp):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    import api
    importlib.reload(api)
    client = TestClient(api.app)
    res = client.post("/compare", json={"question": "Is ambulance covered?"}).json()
    url = res["rows"][0]["sources"][0]["url"]
    assert url.startswith("/documents/allianz/") and "#page=" in url
    pdf = client.get(url.split("#")[0])
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"
    assert client.get("/documents/bupa/..%2F..%2Fsecret.pdf").status_code == 404


# ---------------------------------------------------------------- v3.4

def test_footnote_markers_removed():
    import rag_pipeline as rp
    assert rp.strip_footnote_markers("pre-existing ailments 2 months1 or") == "pre-existing ailments 2 months or"
    assert rp.strip_footnote_markers("Schedule (MBS)2 fee") == "Schedule (MBS) fee"
    assert rp.strip_footnote_markers("Group A1; and Group A2") == "Group A1; and Group A2"
    assert rp.strip_footnote_markers("COVID-19 and $1,000") == "COVID-19 and $1,000"


def test_significance_tool(tmp_path):
    import json, subprocess, sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(root, "tools"))
    import significance as sig
    assert sig.mcnemar_exact(5, 5) == 1.0
    assert round(sig.mcnemar_exact(0, 10), 5) == 0.00195
    base = [{"qid": f"Q{i}", "category": "normal", "hit": i < 3, "page_hit": i < 3, "refused": False,
             "provider_leak": True, "correct_refusal": None, "answer": "x", "retrieved_chunk_ids": ["a_b_p001_c00"]}
            for i in range(12)]
    better = [dict(r, hit=True, page_hit=True, provider_leak=False) for r in base]
    (tmp_path / "results").mkdir()
    json.dump(base, open(tmp_path / "results/raw_unfiltered.json", "w"))
    json.dump(better, open(tmp_path / "results/raw_filtered.json", "w"))
    out = subprocess.run([sys.executable, os.path.join(root, "tools/significance.py")], cwd=tmp_path,
                         capture_output=True, text=True).stdout
    assert "| retrieval hit | 12 | 25.0% | 100.0% | +75.0 pp" in out and "0.0039 *" in out
    mock = [dict(r, answer="[mock answer for 'x']") for r in base]
    json.dump(mock, open(tmp_path / "results/raw_filtered.json", "w"))
    r = subprocess.run([sys.executable, os.path.join(root, "tools/significance.py")], cwd=tmp_path,
                       capture_output=True, text=True)
    assert r.returncode != 0 and "MOCK" in (r.stderr + r.stdout)


# ---------------------------------------------------------------- v3.5

def test_helpful_refusal_with_contact(rp, monkeypatch):
    rp.CONTACTS["bupa"] = ("1800 000 000", "Bupa store", "bupa_test_policy.pdf")   # phrase from fixture p.3
    monkeypatch.setattr(rp, "generate", lambda m: rp.REFUSAL_TEXT)
    r = rp.run_query("How much will a dentist in Perth cost tomorrow?", provider="bupa")
    assert r["refused"] and "Bupa's policy documents" in r["answer"]
    assert r["contact"] and r["contact"]["page"] == 3 and "page 3" in r["answer"]
    rp.CONTACTS["bupa"] = ("1800 999 999", "1800 999 999", "bupa_test_policy.pdf")   # not in the PDF
    r = rp.run_query("How much will a dentist in Perth cost tomorrow?", provider="bupa")
    assert r["refused"] and r["contact"] is None and "1800 999 999" not in r["answer"]


def test_missing_figure_repair(rp, monkeypatch):
    replies = iter(["Yes, there is a waiting period [1].", "Bupa members wait 3 month [1]."])
    monkeypatch.setattr(rp, "generate", lambda m: next(replies))
    r = rp.run_query("How long is the waiting period for pre-existing conditions?", provider="bupa")
    assert r["answer"] == "Bupa members wait 3 month [1]." and r["repaired_from"]
    # yes/no questions are left alone
    monkeypatch.setattr(rp, "generate", lambda m: "Yes, ambulance is covered [1].")
    r = rp.run_query("Is ambulance covered?", provider="bupa")
    assert "repaired_from" not in r


def test_government_docs_in_product_not_in_evaluation(rp):
    q = "Must every insurer cover emergency ambulance services?"
    prod = rp.answer(q, provider="bupa", top_k=6)
    assert {c["provider"] for c in prod["chunks"]} <= {"bupa", "government"}
    assert "government" in {c["provider"] for c in prod["chunks"]}
    ev = rp.run_query(q, provider="bupa", top_k=6)
    assert {c["provider"] for c in ev["chunks"]} == {"bupa"}
    with pytest.raises(ValueError):
        rp.run_query(q, provider="nosuch", include_shared=True)
    assert "government" not in rp.list_providers()


def test_export_answers(rp, tmp_path, monkeypatch):
    import csv, sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(root, "tools"))
    import export_answers as ex
    gold = tmp_path / "gold.csv"
    gold.write_text("qid,question,provider,answerable,category\n"
                    "N1,Is ambulance covered?,bupa,TRUE,normal\n"
                    "U1,Can I get a gym discount?,allianz,FALSE,unanswerable\n")
    monkeypatch.chdir(tmp_path)
    ex.export(str(gold))
    rows = list(csv.DictReader(open(tmp_path / "results/answers_for_grading.csv")))
    assert len(rows) == 4 and {r["mode"] for r in rows} == {"filtered", "unfiltered"}
    f = next(r for r in rows if r["qid"] == "N1" and r["mode"] == "filtered")
    assert f["right_insurer"] == "Y" and "Bupa" in f["sources"] and f["correct"] == ""


def test_retrieval_only_mode_never_calls_llm(rp, monkeypatch):
    def boom(m):
        raise AssertionError("LLM called in llm=none mode")
    monkeypatch.setattr(rp, "generate", boom)
    for q in ("How long is the waiting period for pre-existing conditions?", "How much is a script?",
              "Is there a deadline to claim?"):
        rp.run_query(q, provider="bupa", llm="none")
        rp.run_query(q, llm="none")


# ---------------------------------------------------------------- v3.7

def test_cover_levels_labelled():
    import rag_pipeline as rp
    assert rp.cover_level("Essentials_OSHC_Cover_Summary.pdf") == "Essentials OSHC"
    assert rp.cover_level("Medibank_Comprehensive_OSHC_Brochure.pdf") == "Comprehensive OSHC"
    assert rp.cover_level("Medibank_OSHC_Member_Guide.pdf") == ""
    hits = [({"provider": "medibank", "document": "Essentials_OSHC_Cover_Summary.pdf", "page": 2,
              "text": "Annual limit $500", "section": ""}, 0.9),
            ({"provider": "medibank", "document": "Medibank_Comprehensive_OSHC_Brochure.pdf", "page": 10,
              "text": "Annual limit $1,000", "section": ""}, 0.8)]
    ctx = rp.format_context(hits)
    assert "[1] Medibank (Essentials OSHC)" in ctx and "[2] Medibank (Comprehensive OSHC)" in ctx
    assert "cover level" in rp.SYSTEM_PROMPT


def test_clean_tables_removed_from_page_text(tmp_path):
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph
    from reportlab.lib.styles import getSampleStyleSheet
    import rag_pipeline as rp
    path = str(tmp_path / "t.pdf")
    t = Table([["Service", "Benefit"], ["GP visits", "We pay 100% of the fee"],
               ["Specialists", "We pay 85% of the fee"]])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 1, (0, 0, 0))]))
    SimpleDocTemplate(path, pagesize=A4).build(
        [Paragraph("Intro paragraph about benefits outside the table.", getSampleStyleSheet()["Normal"]), t])
    (text, tabs), = rp._read_pdf(path, tables=True)
    assert tabs and any("GP visits - Benefit: We pay 100% of the fee" in l for l in tabs[0][1])
    assert "Intro paragraph" in text and "85%" not in text      # table text only in the table version
    (text2, _), = rp._read_pdf(path, tables=False)
    assert "85%" in text2                                       # tables off -> kept in page text


# ---------------------------------------------------------------- v3.8

def test_stream_replaces_declined_answer(rp, monkeypatch):
    monkeypatch.setattr(rp, "generate_stream", lambda m: iter(["The passages do not mention ", "this at all."]))
    evs = list(rp.stream_query("Can I use OSHC for a gym membership?", provider="bupa"))
    rep = [e for e in evs if e["type"] == "replace"]
    assert rep and rep[0]["reason"] == "not_in_documents"
    assert evs[-1]["result"]["refused"] and rep[0]["text"] == evs[-1]["result"]["answer"]


def test_follow_up_keeps_students_words(rp, monkeypatch):
    def fake(messages):
        if "Standalone question" in messages[-1]["content"]:
            return "What is the cost of OSHC for stomach pain?"      # a rewrite that drops "GP"
        return "GP visits are covered [1]."
    monkeypatch.setattr(rp, "generate", fake)
    hist = [{"role": "user", "content": "Is physio covered?"}, {"role": "assistant", "content": "..."}]
    ctx = rp.retrieve("how much could it cost for a gp for stomach pain", provider="bupa", history=hist)
    assert "gp" in ctx["search_query"].lower() and "stomach" in ctx["search_query"].lower()
    assert "how much could it cost for a gp" in ctx["messages"][-1]["content"]


def test_prompt_rules():
    # v3.8 tried stronger wording ("start with 'It depends on'", "add 'The documents don't
    # name X'"); the 3B model overused both and the answer check dropped from ~13/14 to
    # ~9/14 on manual reading, so the v3.7 wording is kept. Do not change it without
    # re-running tools/pipeline_check.py --answers before and after.
    import rag_pipeline as rp
    assert "give the answer for each case" in rp.SYSTEM_PROMPT
    assert "don't mention the specific condition by name" in rp.SYSTEM_PROMPT
    assert not rp.is_refusal("GP visits are covered [1]. The documents don't mention stomach pain by name.")


# ---------------------------------------------------------------- website

def test_website_and_baseline(rp):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    import api
    importlib.reload(api)
    client = TestClient(api.app)
    page = client.get("/")
    assert page.status_code == 200 and "OSHC Navigator" in page.text and "/ask/stream" in page.text
    base = client.post("/ask", json={"question": "Is ambulance covered?", "baseline": True}).json()
    assert base["provider"] is None and "chunks" not in base
    mine = client.post("/ask", json={"question": "Is ambulance covered?", "provider": "bupa"}).json()
    assert mine["provider"] == "bupa"


def test_emergency_number_not_flagged():
    import rag_pipeline as rp
    assert rp.verify_numbers("Call 000 in an emergency [1].", ["Ambulance is covered."]) == []


def test_small_talk_is_not_turned_into_a_question(rp):
    r = rp.run_query("you have enough info right", provider="bupa")
    assert r["refusal_reason"] == "small_talk" and r["sources"] == []
    assert not rp.is_small_talk("Is ambulance covered?")
    assert not rp.is_small_talk("Hi, is dental covered?")


def test_meta_sentence_stripped():
    import rag_pipeline as rp
    assert rp.strip_meta("You have enough information to answer the question. Yes [1].") == "Yes [1]."
    assert rp.strip_meta("Yes, you are covered [1].") == "Yes, you are covered [1]."


def test_evaluation_endpoint_never_invents_results(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    import api
    monkeypatch.setattr(api, "HERE", str(tmp_path))
    client = TestClient(api.app)
    r = client.get("/evaluation").json()
    assert r["available"] is False and r["modes"] == []
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "metrics.csv").write_text(
        "mode,questions,provider_leak_rate_%\nunfiltered,4,75.0\nfiltered,4,0.0\n")
    r = client.get("/evaluation").json()
    assert r["available"] and r["modes"][0]["provider_leak_rate_%"] == 75.0


def test_waiting_period_is_not_a_flat_no():
    import rag_pipeline as rp
    src = ["You cannot claim for any treatment you receive while a waiting period applies "
           "to your policy if the treatment arises from a pre-existing condition."]
    assert rp.needs_waiting_repair("I had asthma before. Can I claim for it?", "No [1]. You cannot claim.", src)
    # a correct "No" is left alone: the question is about waiting itself ...
    assert not rp.needs_waiting_repair("Do I have to wait before I can see a GP?", "No, you don't [1].", src)
    # ... or the sources say nothing about a waiting period
    assert not rp.needs_waiting_repair("Will Bupa pay for a non-urgent ambulance?", "No [1].",
                                       ["Non-emergency ambulance transport is not covered."])
    assert "A waiting period delays cover" not in rp.SYSTEM_PROMPT   # prompt stays as validated in v3.7


def test_flat_no_about_something_the_documents_never_mention(rp, monkeypatch):
    assert rp.unsupported_no("Does my cover include veterinary treatment for my pet?", "No [1].",
                             ["Dental treatment is not covered unless it meets the MBS."])
    # a "No" the passages actually talk about is kept
    assert not rp.unsupported_no("Will Bupa pay if a non-urgent ambulance takes me home?", "No [1].",
                                 ["We do not pay for non-urgent ambulance transport home."])
    assert not rp.unsupported_no("Is my pet covered?", "Yes, see [1].", ["nothing"])
    # end to end: the model's guess becomes the helpful refusal
    monkeypatch.setattr(rp, "generate", lambda m: "No [1].")
    r = rp.run_query("Does my cover include veterinary treatment for my pet?", provider="bupa")
    assert r["refused"] and r["refusal_reason"] == "unsupported_no" and r["repaired_from"] == "No [1]."


def test_bare_yes_before_a_condition_becomes_it_depends():
    import rag_pipeline as rp
    t = "Yes [1][2]. If your policy is 2 years or longer, there is no waiting period; if it is shorter, 12 months [3]."
    assert rp.soften_bare_lead(t).startswith("It depends [1][2]. If your policy")
    for keep in ("Yes, the paramedics' bill will be paid [1].", "No, Bupa will not pay for non-urgent transport [1]."):
        assert rp.soften_bare_lead(keep) == keep


def test_non_emergency_uses_the_policy_wording():
    import rag_pipeline as rp
    assert "immediate professional attention not required" in rp.expand_query("Is non-emergency transport covered?")


def test_it_depends_only_for_a_bare_yes():
    import rag_pipeline as rp
    t = "Yes, there is a deadline for getting money back. [3] If you haven't paid, if not, they pay the provider."
    assert rp.soften_bare_lead(t) == t


def test_pre_existing_answer_must_mention_the_wait():
    import rag_pipeline as rp
    ev = ["You cannot claim for any treatment you receive while a waiting period applies "
          "to your policy if the treatment arises from a pre-existing condition."]
    q = "I had asthma before I came to Australia. Can I claim for it?"
    assert rp.missing_waiting_period(q, "Yes, you can claim for asthma [1].", ev)
    assert not rp.missing_waiting_period(q, "Yes, after the 12-month waiting period [1].", ev)
    assert not rp.missing_waiting_period("Is dental covered?", "Yes [1].", ev)


def test_placeholder_and_recommendation_rewrite(rp, monkeypatch):
    monkeypatch.setattr(rp, "generate", lambda m: "The contribution is $30 [n] [1].")
    r = rp.run_query("How much does a script cost?", provider="bupa")
    assert "[n]" not in r["answer"]
    called = []
    monkeypatch.setattr(rp, "condense_question", lambda q, h: called.append(q) or "What is OSHC?")
    r = rp.run_query("Which insurer is better?", provider="bupa",
                     history=[{"role": "user", "content": "Is dental covered?"}, {"role": "assistant", "content": "Yes [1]."}])
    assert r["refusal_reason"] == "recommendation_request" and not called and r["standalone_question"] is None


def test_uncited_figure_gets_its_source(rp, monkeypatch):
    monkeypatch.setattr(rp, "generate", lambda m: "The waiting period is 6 months.")
    r = rp.run_query("How long is the waiting period for pre-existing conditions?", provider="allianz")
    assert r["citations"] and r["verified"] and r["sources"][0]["provider"] == "allianz"
    # a figure that is in no passage is never shown: the answer becomes "not in your documents"
    monkeypatch.setattr(rp, "generate", lambda m: "The waiting period is 8 months.")
    r = rp.run_query("How long is the waiting period for pre-existing conditions?", provider="allianz")
    assert r["refused"] and r["refusal_reason"] == "unsupported_answer"
    assert r["repaired_from"] == "The waiting period is 8 months."


def test_answer_without_any_source_is_not_shown(rp, monkeypatch):
    monkeypatch.setattr(rp, "generate", lambda m: "Yes, that is covered.")
    r = rp.run_query("Is ambulance covered?", provider="bupa")
    assert r["refused"] and r["refusal_reason"] == "unsupported_answer"


def test_unsupported_sentence_dropped_rest_kept(rp, monkeypatch):
    monkeypatch.setattr(rp, "generate", lambda m: "Ambulance transport is covered [1]. It costs $999 per trip [1].")
    r = rp.run_query("ambulance", provider="bupa", top_k=3)
    assert not r["refused"] and "$999" not in r["answer"] and r["verified"] and r["citations"]
