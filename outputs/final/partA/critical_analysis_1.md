
**Critical Analysis 1: diminishing returns of K** *(generated from this run; n = 1000)*

* **Where the gain is.** Recall@1 = 0.790. The biggest single step is K=1→2
  (+9.0pp). Recall@3 = 0.912, Recall@5 = 0.940, Recall@10 = 0.964.
* **Point of diminishing returns: K = 5.** After K=5, every extra candidate adds less than 1pp of recall.
  K=1→5 recovers 15.0pp, while K=5→10 adds only 2.4pp more.
  By the coverage rule, K = 4 already reaches 95% of Recall@10.
* **How sharp is the knee?** Over 1000 bootstrap resamples the gain rule chose K=5 in
  54% of them (K=5: 54%, K=7: 10%, K=8: 29%).
  It is a soft knee rather than a sharp one: the curve flattens gradually, so a range of K around 5 is defensible. For a downstream reader or re-ranker we would use **K = 5**: it reaches
  98% of the recall of the full Top-10 list with a much shorter list.
* **Why it flattens.** All candidates come from **one** paragraph. 44% of the candidates at ranks 2–10 overlap the top-1 span (sub-spans, or the same phrase with extra words); the rest are other phrases from the same paragraph. Once the answer is not in the top few, deeper candidates rarely contain it (see the gains table). The 3.6% of questions with no correct candidate even
  at K=10 are failures a longer list cannot fix.
* **Answerable vs unanswerable.** Answerable: R@1 = 0.748 → R@3 = 0.920 → R@10 = 0.966.
  Unanswerable: R@1 = 0.832 → R@3 = 0.904 → R@10 = 0.962.
  Unanswerable questions do **not** saturate at K=1: they gain 13.0pp from K=1 to K=10 (answerable: 21.8pp). So `[NO_ANSWER]` is often ranked just *below* one or more spans: the null score competes with span scores and loses narrowly.
* **Strict vs lenient relevance.** With F1 ≥ 0.5, Recall@1 rises to 0.834. So 4.4pp
  of all questions, i.e. 21% of the strict top-1 errors, are span-boundary
  disagreements rather than wrong answers.
