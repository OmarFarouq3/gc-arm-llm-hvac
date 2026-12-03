llm_paper_rag_fixed_2026-12-03.csv: the dev (seed 42) paper_rag run of 2026-12-03 with the
"fixed" prompt version (PR #36), original bytes (fingerprint 6b31f8fa2c2aaac4, computed before
the prompt version was part of the fingerprint). The same answers are in
../llm_paper_rag_fixedkb.csv with the new fingerprint 5e1052536a5ee09f (prompts verified
identical), so the ablation arm paper_rag_fixedkb reuses them without an LLM call.
experiment_summary_fixed_2026-12-03.csv: the summary of that run.
