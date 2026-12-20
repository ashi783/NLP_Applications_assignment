
**Pipeline B analysis** *(generated from this run: 150 questions, generator `llama3.1:8b`, judge `qwen2.5:7b`,
prompt v2)*

* **Retrieval.** The gold paragraph is in the top 3 for 79% of questions
  (Recall@1 = 0.63). When it is missing, the right behaviour on an answerable question is to abstain.
* **Abstention.** The "Unanswerable" flag has precision 0.77 and recall 0.65: the generator answered
  26 of 75 unanswerable questions.
* **Prompting and abstention.** Prompt v2 raised flag recall: 0.65 vs 0.51 with v1 (unanswerable questions answered: 26 vs 37). The trade-off: abstentions on answerable questions 15 vs 9, and HasAns F1 0.56 vs 0.66 (partly because v2 answers in full sentences).
* **Faithfulness.** Answers to answerable questions are grounded (faithfulness 0.94), but when the generator answers an *unanswerable* question its faithfulness drops to 0.60 (26 answers). Hallucination is concentrated in false-premise questions: the model fills the gap with a plausible detail that the context does not state, or with outside knowledge.
* **Is the judge trustworthy?** On 20 probe questions, faithfulness ranked the correct answer above the
  hallucinated one in 85% of cases (means 0.91 vs
  0.42). For abstentions, the judge missed an answer that *was* in the context
  22% of the time, so the "abstention justified" score (0.94) may be optimistic by up
  to that error rate. It also called 12% of unanswerable questions answerable, which would wrongly mark a
  justified abstention as unfaithful. On the real answers, 2 of 32 answers that match the gold (F1 ≥ 0.8) were still judged unfaithful (< 0.5): false negatives of claim verification (see 7.1).
* **Answer Relevance.** Rubric mean 4.08/5, reverse-question similarity 0.50;
  the combined score is a relative measure, not a percentage.
  * On the probes, the rubric ranks the correct answer above off-target answers in 70% of cases, circular answers in 75% of cases; it does **not** reliably separate redundant answers (35%)
  * Reverse-question similarity (correct 0.23): it penalises off-target (0.12), circular (0.14), but cannot see redundant (0.23), hallucinated (0.23), which score as high as the correct answer. The rubric is needed for what it misses.
  * The two components barely agree with each other (Spearman 0.03), and combined relevance barely tracks
    correctness (Spearman with F1 0.02). 6 of 32 gold-matching answers got a rubric of 2 or less: the judge sometimes reads a correct short answer as not addressing the question. These are judge errors, not relevance failures.
* **Metric failures and biases.**
  * EM/F1 punish wording, not content: on answerable questions HasAns EM is 0.35 but F1 is 0.56,
    and full-sentence answers lose EM even when correct. The judge metrics don't have this problem, but have the errors above.
  * Judge scores are sensitive to the prompt. During development the rubric marked correct short answers down for brevity
    until its prompt said a bare phrase of the right type is a complete answer; it still under-rates them somewhat.
  * 0 faithfulness verdicts could not be parsed and were left out (NaN), not scored.
  * The judge is from a different model family than the generator, which limits self-preference bias.
