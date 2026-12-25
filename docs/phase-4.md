# Phase 4 implementation and verification

- Phase 3 lexical index retained unchanged; named scheme aliases and overview intent route added separately. "What is PM-KISAN?" now selects in-pmkisan-benefit instead of exclusions.
- Auto Tamil script detection, explicit Tamil/English override, one-question cloud consent. No Tanglish detector.
- Gemini 3.1 Flash-Lite text-only REST adapter (https://ai.google.dev/api/generate-content). Free pricing verified on https://ai.google.dev/gemini-api/docs/pricing on 2026-12-24; user account eligibility not verified. No billing activation; app requires unbilled project confirmation and key, caps at 10 attempts per process, pauses after HTTP/network/parse failure.
- Constrained composition validates exact full evidence text and IDs, strips provider-generated URLs from the design entirely. Server alone derives citations and wraps approved evidence. It cannot ensure correct relevance or freshness, and does not allow free paraphrasing yet.
- Existing Phase 3 protocols preserved. Phase 4 evaluation is an offline response-selection regression, not equivalent to the Phase 3 raw ranked retrieval Recall@1, and not a generative QA score.

Local development environment (Python 3.12.16) results:
- 43 automated tests passed, including 20 new phase-4 tests. Provider calls were mocked. No real API key or online requests used.
- Dev: 15/16 answerable top-one evidence selections (93.75%), 19/20 refusal classifications (95%).
- Test: 22/24 answerable top-one evidence selections (91.67%), 29/30 refusal classifications (96.67%).
- Known failures: PMSBY English coverage question refused; APY Tamil entry age refused; PMMVY Tamil first-child query retrieved second-child section. The latter is a meaningful topic-selection error; do not use the system for personal eligibility decisions. Keep these failures in regression tracking, collect a new independent test set before future optimization.
- Benchmark held-out split was previously evaluated during Phase 3, and scores were inspected; do not claim independent validation.
- Windows Python 3.13.2 and live provider require user verification. No additional packages added.

The tests, results JSON files, dataset hashes, and separate baseline allow later reproduction. Full scheme documents and independent bilingual review still pending.
