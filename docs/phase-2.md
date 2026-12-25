# Phase 2 — Data provenance and review checklist

## Admission criteria
Only factual claims supported by retrieved official government or statutory authority text have been admitted. Source entries retain URLs and section/page locators (PDF page is the URL's physical page, not necessarily the printed page). Source observation is not a last-modified timestamp. Partial facts are deliberately labelled; if an amount is recorded from a dated policy announcement it should not be treated as a guaranteed current benefit. Scheme-level eligibility, local implementation and live status require further official checking.

## Known limitations
- These are 15 narrow source-backed summaries, not exhaustive government scheme regulations.
- Original web/PDF sources have not been downloaded or archived in this package. Use the official URLs to retrieve original texts before making document-level research claims.
- English source paraphrases are the default research corpus; project Tamil translations are kept separate. No native-Tamil source corpus is claimed.
- The 50 questions and reference answers were authored against this corpus; they are not independently human-validated or representative of all citizen questions.
- No actual scheme approval, medical advice, application status or financial recommendation is generated.
- No performance results yet. A small, curated corpus is suitable for a feasibility pilot, not a generalizable research conclusion.
- Review source dates and any updated rules before deploying the service; the general PM-JAY cover record does not cover special expansions, and the breakfast scheme source describes the original scope.
- The scheme and answerable-query split is group-separated, but all scheme evidence is searchable in a RAG experiment. This is an evaluation split, not training data isolation for a fine-tuned model.

## Manual review procedure
1. Open each official source URL and verify document title, section, page locator, date and the English summary. Download permissible original documents to data/raw for future ingestion; keep document versions.
2. Have a fluent independent Tamil reviewer confirm each translation and question, including currency, units, qualifiers and terminology.
3. For each answerable question, verify that the referenced evidence is sufficient and that the question's reference answer is supported. Record alternative relevant evidence IDs where appropriate.
4. For each refusal case, confirm the fixed corpus does not contain sufficient information. Do not label unknown information false.
5. Record reviewer role and date using the review log template. Resolve disagreements before freezing the benchmark. Keep held-out labels away from tuning.
6. Run scripts/build_dataset.py after changes; increment dataset version and preserve prior manifest hashes and experiment logs.

## Phase 3 evaluation protocol
- Run retrieval first using only data/processed/corpus_en.jsonl. Do not index evaluation files.
- Score Recall@k and MRR on answerable questions separately for Tamil and English. Deduplicate by evidence_id. For later full-document ingestion redesign chunk-to-gold mapping rather than comparing incompatible identifiers.
- Score refusal behavior separately on refusal-labelled questions; retrieval of related but insufficient evidence is not a supported answer.
- Use only dev split for tuning. Record model versions, settings, retrieval depth, latency, cost, dataset hashes, date and failures before accessing held-out scores.
- The bilingual questions are paired, not statistically independent. Report pair-aware analysis and expand with independently written queries before publication.
