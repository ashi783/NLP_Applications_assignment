
**Critical Analysis 2: low Recall@1 but high MRR** *(generated from this run; n = 1000)*

* **The gap.** MRR = 0.855 vs Recall@1 = 0.790, a gap of 0.065. **90 questions
  (9.0%)** have Recall@1 = 0 but RR = 0.5: the correct answer was ranked **second**.
  The model found it but did not put it first.
* **What went wrong in those 90 cases:**
  * 37 – over-abstained ([NO_ANSWER] beat the correct span)
  * 32 – boundary error (overlapping span ranked first)
  * 18 – answered an unanswerable Q (span beat [NO_ANSWER])
  * 3 – wrong span (different entity or phrase)

  Over-abstaining and answering unanswerable questions are both decisions between a span and `[NO_ANSWER]`. That means
  the **null score and the span scores are on different scales**. Boundary errors are partly an artefact of strict EM.
* **Do the scores carry signal?** The mean top-1 confidence is 0.76 when the top-1 is correct and
  0.41 on these near-misses. The top-1 vs correct-answer margin on near-misses averages
  0.296, against a top-1 vs runner-up margin of 0.703 on correct answers.
  Yes: low confidence and small margins flag the risky decisions (ranking calibration), so a **re-ranker, a tuned null threshold, or answering only above a confidence threshold** could recover some of them.
* **Absolute calibration.** ECE = 0.117. Weighted over the bins, accuracy minus confidence = +0.106, so on
  balance the model is **under-confident** (615 questions fall in bins where accuracy exceeds confidence, 385 where
  it falls short; see the reliability diagram). The span score `P(start)·P(end)` is not normalised over all spans and the
  null option, so it is a ranking score rather than a probability. Low Recall@1 with high MRR is the signature of scores
  that **order candidates well but are not calibrated enough to make the final decision**: the right answer is near the
  top, and the arg-max is where it fails.
* **Implication.** Recall@1 alone understates the reader. MRR shows the knowledge is there; the weak point is the final
  decision, and the standard fix for SQuAD v2 is a **null-score threshold tuned on held-out data** (or temperature scaling
  of the scores).
