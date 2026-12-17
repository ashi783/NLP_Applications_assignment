# Assignment 1 (PS21): Work Plan: Building and Evaluating QA Systems on SQuAD v2.0

## 0. Requirements → where they are met
| Brief item | Marks | Where |
|---|---|---|
| Pipeline A: encoder extractive QA, Top-K candidates with confidence scores, "no answer" flag | 3 | Part A §3 (`extractive.py`) |
| Pipeline B: decoder LLM RAG, synthesised answer, prompted "Unanswerable" | 3 | Part B §2–5 (`retrieval.py`, `rag.py`, `llm.py`) |
| Recall@K, MRR, MAP **from scratch** | 2 | `rank_metrics.py`, Part A §4 |
| Recall@K plot for K=1..10, diminishing-returns analysis | (in 2) | Part A §4.1 |
| Low Recall@1 / high MRR cases, calibration analysis | (in 2) | Part A §5 |
| Faithfulness via LLM-as-a-Judge | 2 | `judge.py`, Part B §6–7 |
| Answer Relevance that penalises off-target, redundant and circular answers | (in 2) | `judge.py`, Part B §6–7 |
| Execution logs: context, response, Unanswerable flags | Part B deliv. | Part B §5.1 |
| Screenshots of test cases, BITS Virtual Lab usage | Part C | `screenshots/`, checklist in `RUN_ON_LAB.md` |
| *Objective:* correlation of the metrics with human judgement | (quality) | Part B §8 (optional, recommended) |

## 1. Key decisions
| Decision | Choice | Why |
|---|---|---|
| Evaluation split | SQuAD v2 **validation** (11,873 Q, ~50% unanswerable) | The models were trained on the train split, so scoring on it would inflate results |
| Sample sizes | A: 1,000 balanced (seed 42); B: 150 balanced | A is cheap on a GPU. B costs about 5 LLM calls per question. Both are configurable. |
| Pipeline A model | `deepset/roberta-base-squad2` | RoBERTa-base as the brief suggests, already fine-tuned on SQuAD 2.0 with a no-answer head |
| No-answer handling (A) | The null score joins the ranking as `[NO_ANSWER]` | The flag is part of the Top-K list, so the rank metrics evaluate it as well |
| Relevance for A | Strict EM (primary) + lenient F1≥0.5 | Strict EM gives MAP ≈ MRR. F1 creates several relevant variants, so MAP differs. We discuss this. |
| MAP normaliser | R = relevant candidates retrieved | SQuAD reference answers are paraphrases of one answer. The classic "R = all golds" normaliser would penalise unfairly. |
| Retriever | all-MiniLM-L6-v2, exact cosine over 1,204 paragraphs | Small knowledge base, so no vector DB needed. Retrieval scored with our own Recall@K and MRR. |
| Generator | `llama3.1:8b` on Ollama (the brief suggests Llama-3-8B) | Runs locally on the lab GPU. Fallback `llama3.2:3b`. |
| Judge | `qwen2.5:7b`, a **different family** from the generator | Reduces self-preference bias. Temperature 0, JSON mode. |
| Faithfulness | Claim decomposition → per-claim verification (RAGAS-style) | An interpretable score, and each verdict carries a reason |
| "Unanswerable" replies | Faithful only if the judge confirms the answer is **not** in the context | Abstaining shouldn't score as free faithfulness |
| Answer Relevance | 0.5 × reverse-question cosine + 0.5 × rubric (1–5) | Cosine catches drift but misses repetition. The rubric adds explicit redundancy and circularity penalties. |
| Code layout | `src/qa` modules, copied into self-contained notebooks by `scripts/build_notebooks.py` | Same pattern as the LLM assignment: one file to upload, and the tested code is the graded code |

## 2. Phases and status
- [x] **Phase 0: Repo scaffold:** layout, docs, requirements, `.gitignore`, Ollama setup script
- [x] **Phase 1: Code:** all `src/qa` modules, unit tests for the metrics, notebook builder
- [x] **Phase 2: Local smoke test (CPU):** Part A run end to end on 40 Q (EM 0.78, close to the published ~0.80); Part B run end to end on 10 Q with the HF backend and Qwen2.5-0.5B (plumbing only; the scores need the real 7–8B models)
- [ ] **Phase 3: Lab run of Part A:** run all on the BITS lab, save it to `outputs/final/`, take screenshots
- [ ] **Phase 4: Lab run of Part B:** run all (the notebook installs Ollama and pulls the models itself), save, take screenshots
- [ ] **Phase 5: Write-up:** replace the *"To finalise"* markdown cells with the real analysis (diminishing returns, calibration, judge findings, metric biases)
- [ ] **Phase 6 (optional): Human eval:** 30 rows of `human_eval.csv`, Spearman vs the metrics
- [ ] **Phase 7: Submission:** executed notebooks + HTML, screenshots folder, zip

## 3. Suggested team split
| Who | Owns |
|---|---|
| Member 1 | Part A lab run and Critical Analyses 1 & 2 |
| Member 2 | Ollama setup on the lab and the Part B run |
| Member 3 | Judge write-up, metric-bias discussion, human evaluation |
| All | Screenshots (each member's lab usage), final review |
