# OSHC Navigator — REAL CSV data

These files are derived from the actual Medibank, Allianz, Bupa and Australian Government PDFs already included in the uploaded `oshc-rag-navigator` repository.

## Files

- `real_document_manifest.csv`
  Inventory of the 9 active source PDFs, including page count and SHA-256 hash.

- `real_policy_pages.csv`
  Page-level text extracted from the real PDFs. One row per PDF page.

- `real_policy_chunks.csv`
  902 real text chunks produced using the project's current chunking logic (~500 characters, 50-character overlap). This is suitable as pre-chunked RAG input.

- `real_policy_facts.csv`
  Curated, human-readable real policy facts with provider, document, page, reference chunk IDs, and the underlying source chunk text.

- `real_gold_set_sample.csv`
  Evaluation-ready sample compatible with the repository's `evaluate.py` schema:
  `qid,question,provider,answerable,reference_chunk_ids,reference_pages,expected_answer,category`.

- `real_student_scenarios.csv`
  Scenario prompts linked to the real gold-set questions.

## Important

These are NOT synthetic policy facts. The answerable rows are grounded in the actual PDFs in your uploaded repository.

However, insurance documents can change. Keep the document version/hash with your experiment, and do not mix the superseded Allianz document into the active knowledge base unless you are explicitly testing policy-version leakage.

For the graded project, manually review the gold answers with your group before treating them as final ground truth. This is especially important where policy wording contains conditions, exceptions, or table formatting.
