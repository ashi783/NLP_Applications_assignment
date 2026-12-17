"""Build PartA_Extractive_QA.ipynb and PartB_RAG_QA.ipynb from src/qa/*.py and the cells below.

The modules in src/qa are copied into the notebooks unchanged (minus the package-relative
imports), so each notebook is a single self-contained file. Upload one notebook to the BITS
Virtual Lab or Colab and it runs, and the graders see exactly the code that was tested.

Usage:  python scripts/build_notebooks.py           (from the project root)
Edit src/qa/*.py or this file, never the generated .ipynb files directly.
"""
from __future__ import annotations

import re
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent


class NB:
    def __init__(self):
        self.cells = []

    def md(self, s: str):
        self.cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))

    def code(self, s: str):
        self.cells.append(nbf.v4.new_code_cell(s.strip("\n")))

    def module(self, name: str, blurb: str):
        src = (ROOT / "src" / "qa" / f"{name}.py").read_text(encoding="utf-8")
        src = re.sub(r"^from \.\w+ import .*\n", "", src, flags=re.M)
        assert "from ." not in src, f"multi-line relative import left in {name}.py"
        self.md(f"#### `{name}.py`: {blurb}")
        self.code(src)

    def save(self, path: Path):
        nb = nbf.v4.new_notebook()
        nb.cells = self.cells
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nb.metadata["language_info"] = {"name": "python"}
        nbf.write(nb, str(path))
        print(f"wrote {path.relative_to(ROOT)}  ({len(self.cells)} cells)")


SETUP_CELL = r'''
# --- Environment setup: works on the BITS CSIS Virtual Lab, Google Colab, or a local machine ---
import importlib.util, os, platform, subprocess, sys

IN_COLAB = "google.colab" in sys.modules
NEEDED = {"transformers": "transformers>=4.44", "datasets": "datasets>=2.20",
          "sentence_transformers": "sentence-transformers>=3.0", "accelerate": "accelerate",
          "matplotlib": "matplotlib", "pandas": "pandas", "scipy": "scipy", "requests": "requests"}
missing = [pkg for mod, pkg in NEEDED.items() if importlib.util.find_spec(mod) is None]
if missing:
    print("Installing:", missing)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

import torch
print(f"Python {platform.python_version()} | torch {torch.__version__} | Colab={IN_COLAB}")
print("CUDA:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "not available (CPU run)")
try:  # GPU / host details, worth a screenshot as evidence of the Virtual Lab run
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                          "--format=csv"], capture_output=True, text=True).stdout)
except FileNotFoundError:
    pass
print("Host:", platform.node())
'''


# =========================================================================================
# PART A: Extractive QA
# =========================================================================================
def build_part_a() -> NB:
    nb = NB()
    nb.md(r"""
# Part A: Extractive QA on SQuAD v2.0 and Rank-Aware Evaluation
**NLP Applications, Assignment 1 (PS21)**, Pipeline A (3 marks) + Task 2 Part I (2 marks)

| Step | What this notebook does |
|---|---|
| 1 | Load **SQuAD v2.0 validation**, a balanced sample of answerable and unanswerable questions |
| 2 | **Pipeline A:** encoder model `deepset/roberta-base-squad2` returns a ranked **Top-K list of candidate answers with confidence scores**. The **no-answer flag** `[NO_ANSWER]` competes in the same ranking. |
| 3 | **Recall@K, MRR, MAP**, written from scratch |
| 4 | **Recall@K plot for K = 1 to 10** and the diminishing-returns analysis |
| 5 | **Low Recall@1 / high MRR** cases and confidence calibration (reliability diagram, ECE) |

**When is a candidate "relevant"?** For an answerable question, a non-empty span counts as relevant if it matches
one of the reference answers. We use **Exact Match** after SQuAD normalisation (strict, primary) and report
**token F1 ≥ 0.5** (lenient) for comparison. For an unanswerable question, only `[NO_ANSWER]` is relevant.
""")
    nb.md("## 0. Setup")
    nb.code(SETUP_CELL)
    nb.code(r'''
# --- Configuration: every tunable value lives here. Override with environment variables. ---
from pathlib import Path

SEED        = 42
N_QUESTIONS = int(os.environ.get("N_QUESTIONS_A", 1000))   # balanced 50/50; full split = 11873
TOP_K       = 10                                           # length of each ranked candidate list
MODEL_ID    = os.environ.get("EXTRACTIVE_MODEL", "deepset/roberta-base-squad2")
BATCH_SIZE  = 32 if torch.cuda.is_available() else 8
F1_THRESHOLD = 0.5                                         # lenient relevance mode

PROJECT_DIR = Path(os.environ.get("PROJECT_DIR", Path.cwd()))
OUT_DIR = PROJECT_DIR / "outputs" / "partA"
OUT_DIR.mkdir(parents=True, exist_ok=True)
print("Outputs ->", OUT_DIR.resolve())
''')
    nb.md("## 1. Code\nThe modules are copied verbatim from `src/qa/` and unit-tested in `tests/test_metrics.py`.")
    nb.module("text_norm", "SQuAD answer normalisation, Exact Match, token F1")
    nb.module("rank_metrics", "Recall@K, Reciprocal Rank, Average Precision, MRR, MAP (from scratch)")
    nb.module("analysis", "diminishing returns of K and calibration (ECE)")
    nb.module("data", "SQuAD v2.0 loading and balanced sampling")
    nb.module("extractive", "Pipeline A, Top-K candidates with confidence scores")
    nb.code(r'''
# Quick self-test of the metrics on a hand-worked example before trusting them on real data
_r = [0, 1, 0, 1]
assert recall_at_k(_r, 1) == 0 and recall_at_k(_r, 2) == 1
assert reciprocal_rank(_r) == 0.5 and abs(average_precision(_r) - 0.5) < 1e-12
print("metric self-test passed: rels=[0,1,0,1] -> R@1=0, R@2=1, RR=0.5, AP=(1/2+2/4)/2=0.5")
''')

    nb.md("## 2. Data: SQuAD v2.0 validation split")
    nb.code(r'''
set_seed(SEED)
squad = load_squad_v2("validation")
print("Full validation split:"); display(describe(squad))
df = balanced_sample(squad, N_QUESTIONS, seed=SEED)
df["golds"] = df["golds"].apply(unique_golds)
print(f"Evaluation sample (seed={SEED}):"); display(describe(df))
df[["question", "golds", "is_impossible"]].head()
''')

    nb.md(r"""
## 3. Pipeline A: Extractive QA with a Top-K ranked candidate list
`roberta-base-squad2` predicts a start and an end distribution over the context tokens. Long paragraphs are split into
overlapping 384-token windows. The score of a span is `P(start) × P(end)`. The **null score** (start = end = `<s>`) is the
model's "no answer" evidence. It is inserted into the same ranking as `[NO_ANSWER]`, so the system **outputs an explicit
no-answer flag** whenever the null score beats every span. Identical answers found twice (overlapping windows, "the X" vs "X")
are merged before ranking. The span decoding is implemented in `extractive.py` rather than taken from the HF `pipeline`.
""")
    nb.code(r'''
import time
reader = ExtractiveQA(MODEL_ID)
print(f"{MODEL_ID}: {reader.n_parameters()/1e6:.1f}M parameters, device = {reader.device}")

t0 = time.time()
all_cands = reader.predict_topk(df.question.tolist(), df.context.tolist(), k=TOP_K, batch_size=BATCH_SIZE)
elapsed = time.time() - t0
print(f"Ranked Top-{TOP_K} lists for {len(df)} questions in {elapsed:.1f}s ({len(df)/elapsed:.1f} q/s)")
df["candidates"] = all_cands
df["top1"] = [top1_prediction(c) for c in all_cands]

cand_table = candidates_to_frame(df, all_cands)
cand_table.to_csv(OUT_DIR / "topk_candidates.csv", index=False)
print("Saved", OUT_DIR / "topk_candidates.csv", f"({len(cand_table)} rows)")
''')
    nb.md("### 3.1 System output: ranked candidates with confidence scores (sample test cases)")
    nb.code(r'''
import textwrap

def show_case(i, k=5):
    ex = df.iloc[i]
    print("=" * 100)
    print(f"[{ex.id}] {'UNANSWERABLE' if ex.is_impossible else 'ANSWERABLE'} | {ex.title}")
    print("Q:", ex.question)
    print("Context:", textwrap.shorten(ex.context, 350))
    print("Gold:", ex.golds if ex.golds else "[NO_ANSWER]")
    print(f"{'rank':>4}  {'score':>7}  answer")
    for c in ex.candidates[:k]:
        hit = is_relevant(c["answer"], ex.golds, ex.is_impossible)
        print(f"{c['rank']:>4}  {c['score']:7.4f}  {c['answer'] or NO_ANSWER_LABEL}{'   <-- correct' if hit else ''}")

# two answerable and two unanswerable examples (fixed by the seed)
for i in list(df.index[~df.is_impossible][:2]) + list(df.index[df.is_impossible][:2]):
    show_case(i)
''')
    nb.md("### 3.2 Top-1 quality: standard SQuAD v2 EM/F1 and the no-answer flag")
    nb.code(r'''
import pandas as pd

df["em"] = [max_over_golds(exact_match, p, g) for p, g in zip(df.top1, df.golds)]
df["f1"] = [max_over_golds(token_f1, p, g) for p, g in zip(df.top1, df.golds)]
df["flag_no_answer"] = df.top1.eq(NO_ANSWER)

squad_scores = pd.DataFrame({
    "subset": ["All", "HasAns", "NoAns"],
    "n": [len(df), (~df.is_impossible).sum(), df.is_impossible.sum()],
    "EM": [df.em.mean(), df[~df.is_impossible].em.mean(), df[df.is_impossible].em.mean()],
    "F1": [df.f1.mean(), df[~df.is_impossible].f1.mean(), df[df.is_impossible].f1.mean()],
}).round(4)
display(squad_scores)

conf = pd.crosstab(df.is_impossible.map({True: "truly unanswerable", False: "answerable"}),
                   df.flag_no_answer.map({True: "flagged [NO_ANSWER]", False: "gave a span"}))
display(conf)
tp = (df.flag_no_answer & df.is_impossible).sum()
prec = tp / max(df.flag_no_answer.sum(), 1); rec = tp / max(df.is_impossible.sum(), 1)
print(f"No-answer flag: precision={prec:.3f} recall={rec:.3f}")
''')

    nb.md(r"""
## 4. Rank-aware evaluation: Recall@K, MRR, MAP
Each question becomes a binary relevance vector over its Top-10 list. The metrics are then:

* **Recall@K** = fraction of questions with at least one relevant candidate in the top K
* **MRR** = mean of 1 / rank of the first relevant candidate (0 if none)
* **MAP** = mean of AP, where AP = (1/R) Σ<sub>k: rel<sub>k</sub>=1</sub> Precision@k, and R = number of relevant candidates retrieved

Under strict EM, a list usually holds only one relevant candidate, so **AP = RR and MAP ≈ MRR**. Under lenient F1,
near-duplicate spans such as "Normandy" and "in Normandy" are both relevant, so MAP also rewards placing *all*
acceptable variants high.
""")
    nb.code(r'''
KS = list(range(1, TOP_K + 1))
for mode in ("em", "f1"):
    df[f"rels_{mode}"] = [relevance_vector([c["answer"] for c in cands], g, imp, mode, F1_THRESHOLD)
                          for cands, g, imp in zip(df.candidates, df.golds, df.is_impossible)]

rows = []
for mode in ("em", "f1"):
    for name, sub in [("All", df), ("Answerable", df[~df.is_impossible]), ("Unanswerable", df[df.is_impossible])]:
        m = evaluate_rankings(sub[f"rels_{mode}"].tolist(), ks=KS, k_max=TOP_K)
        rows.append({"relevance": "EM (strict)" if mode == "em" else f"F1>={F1_THRESHOLD}", "subset": name, **m})
metrics = pd.DataFrame(rows).set_index(["relevance", "subset"])
pd.set_option("display.width", 200)
display(metrics[["n_questions", "Recall@1", "Recall@3", "Recall@5", "Recall@10", f"MRR@{TOP_K}", f"MAP@{TOP_K}"]].round(4))
metrics.round(5).to_csv(OUT_DIR / "rank_metrics.csv")
print("Saved", OUT_DIR / "rank_metrics.csv")
''')

    nb.md("### 4.1 Recall@K vs K (K = 1 to 10)")
    nb.code(r'''
import matplotlib.pyplot as plt

def recall_curve(sub, mode="em"):
    return {k: mean_recall_at_k(sub[f"rels_{mode}"].tolist(), k) for k in KS}

curves = {"All questions": recall_curve(df), "Answerable": recall_curve(df[~df.is_impossible]),
          "Unanswerable": recall_curve(df[df.is_impossible]),
          f"All (F1>={F1_THRESHOLD})": recall_curve(df, "f1")}
dr = diminishing_returns_k(curves["All questions"], min_gain=0.01, coverage=0.95)

fig, ax = plt.subplots(figsize=(9, 5.5))
styles = {"All questions": dict(lw=2.8, marker="o"), "Answerable": dict(ls="--", marker="s"),
          "Unanswerable": dict(ls="--", marker="^"), f"All (F1>={F1_THRESHOLD})": dict(ls=":", marker="d")}
for name, c in curves.items():
    ax.plot(KS, [c[k] for k in KS], label=name, **styles[name])
k_star = dr["gain_rule_k"]
ax.axvline(k_star, color="grey", ls="-.", lw=1)
ax.annotate(f"diminishing returns\nK={k_star} (gain <1pp after)", xy=(k_star, curves["All questions"][k_star]),
            xytext=(k_star + 0.6, curves["All questions"][k_star] - 0.12), arrowprops=dict(arrowstyle="->"))
for k in KS:
    ax.text(k, curves["All questions"][k] - 0.045, f"{curves['All questions'][k]:.2f}", ha="center", fontsize=8,
            color="tab:blue")
ax.set(xlabel="K (size of the candidate list)", ylabel="Recall@K", xticks=KS,
       title=f"Pipeline A, Recall@K on SQuAD v2.0 validation (n={len(df)}, {MODEL_ID.split('/')[-1]})")
ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(loc="lower right")
plt.tight_layout(); plt.savefig(OUT_DIR / "recall_at_k.png", dpi=160); plt.show()

gains = pd.DataFrame({"Recall@K": curves["All questions"], "marginal gain (pp)":
                      {k: 100 * g for k, g in dr["gains"].items()}}).T.round(3)
display(gains)
print(f"Gain rule (every later step < 1pp): K = {dr['gain_rule_k']}")
print(f"Coverage rule (>= 95% of Recall@{TOP_K}): K = {dr['coverage_rule_k']}")
''')
    nb.md(r"""
### Critical Analysis 1: the point of diminishing returns
> *To finalise after the lab run, using the numbers printed above and below.*

The cell below writes a data-driven draft. Points to cover in the final text:
1. **How much K=1 → 2 buys.** The first extra slot usually brings the largest gain. These are the near-miss cases where the correct span or `[NO_ANSWER]` ranked second.
2. **Where the curve flattens.** Report the K from the gain rule and from the coverage rule, and justify one choice for the K a downstream reader or re-ranker should see.
3. **Why it flattens.** In extractive QA the candidates come from **one** paragraph. Lower ranks are mostly overlapping
   sub-spans of the same few phrases, so they add little new information. Unanswerable questions saturate almost
   immediately, because `[NO_ANSWER]` is either near the top or absent.
4. **Strict vs lenient relevance.** How much of the remaining gap is span-boundary disagreement (the F1 curve sits higher)?
""")
    nb.code(r'''
c = curves["All questions"]
print(f"Recall@1 = {c[1]:.3f}; Recall@2 = {c[2]:.3f} (+{100*(c[2]-c[1]):.1f}pp); "
      f"Recall@3 = {c[3]:.3f}; Recall@5 = {c[5]:.3f}; Recall@10 = {c[10]:.3f}")
print(f"Going from K=1 to K={dr['gain_rule_k']} recovers {100*(c[dr['gain_rule_k']]-c[1]):.1f}pp; "
      f"K={dr['gain_rule_k']}->10 adds only {100*(c[10]-c[dr['gain_rule_k']]):.1f}pp more.")
for name in ("Answerable", "Unanswerable"):
    cc = curves[name]
    print(f"{name:>12}: R@1={cc[1]:.3f}  R@3={cc[3]:.3f}  R@10={cc[10]:.3f}")
print(f"Lenient F1 curve R@1={curves[f'All (F1>={F1_THRESHOLD})'][1]:.3f} vs strict {c[1]:.3f}: "
      f"{100*(curves[f'All (F1>={F1_THRESHOLD})'][1]-c[1]):.1f}pp of top-1 'errors' are boundary disagreements.")
''')

    nb.md(r"""
## 5. Low Recall@1 but high MRR: what it says about confidence calibration
At the level of a single question, **Recall@1 = 0 with RR ≥ 0.5** means the right answer was ranked **2nd** (RR = 0.5).
It was not missing; it was out-ranked. Across the dataset, the same effect shows up as a large gap between MRR and Recall@1.
We isolate these questions and look at **how confident the model was in the wrong top-1** compared with the correct answer.
""")
    nb.code(r'''
from collections import Counter

df["rr"] = [reciprocal_rank(r) for r in df.rels_em]
df["r_at_1"] = [recall_at_k(r, 1) for r in df.rels_em]
print(f"Dataset level: Recall@1 = {df.r_at_1.mean():.3f}, MRR = {df.rr.mean():.3f}, "
      f"gap = {df.rr.mean() - df.r_at_1.mean():.3f}")

def categorise(ex):
    top = ex.candidates[0]["answer"]
    if ex.is_impossible:
        return "answered an unanswerable Q (span beat [NO_ANSWER])"
    if top == NO_ANSWER:
        return "over-abstained ([NO_ANSWER] beat the correct span)"
    if max_over_golds(token_f1, top, ex.golds) > 0:
        return "boundary error (overlapping span ranked first)"
    return "wrong span (different entity or phrase)"

lo = df[(df.r_at_1 == 0) & (df.rr >= 0.5)].copy()
lo["correct_rank"] = (1 / lo.rr).round().astype(int)
lo["top1_answer"] = lo.candidates.apply(lambda c: c[0]["answer"] or NO_ANSWER_LABEL)
lo["top1_score"] = lo.candidates.apply(lambda c: c[0]["score"])
lo["correct_answer"] = [c[r - 1]["answer"] or NO_ANSWER_LABEL for c, r in zip(lo.candidates, lo.correct_rank)]
lo["correct_score"] = [c[r - 1]["score"] for c, r in zip(lo.candidates, lo.correct_rank)]
lo["score_gap"] = lo.top1_score - lo.correct_score
lo["category"] = lo.apply(categorise, axis=1)

print(f"\nIsolated {len(lo)} / {len(df)} questions ({100*len(lo)/len(df):.1f}%) with Recall@1 = 0 but RR = 0.5 (correct at rank 2)")
display(pd.Series(Counter(lo.category)).sort_values(ascending=False).to_frame("questions"))

right = df[df.r_at_1 == 1]
right_top1 = right.candidates.apply(lambda c: c[0]["score"])
right_margin = right.candidates.apply(lambda c: c[0]["score"] - (c[1]["score"] if len(c) > 1 else 0))
print(f"Mean top-1 confidence: correct top-1 = {right_top1.mean():.3f} | these near-misses = {lo.top1_score.mean():.3f}")
print(f"Mean top-1 vs runner-up margin: correct = {right_margin.mean():.3f} | near-misses (top1 - correct) = {lo.score_gap.mean():.3f}")

cols = ["question", "golds", "top1_answer", "top1_score", "correct_answer", "correct_score", "score_gap", "category"]
lo[cols].to_csv(OUT_DIR / "low_r1_high_mrr_cases.csv", index=False)
display(lo.sort_values("score_gap")[cols].head(12).round(3))
''')
    nb.md("### 5.1 Reliability diagram: is the top-1 confidence score a probability you can trust?")
    nb.code(r'''
conf_top1 = df.candidates.apply(lambda c: c[0]["score"]).to_numpy()
correct_top1 = df.r_at_1.to_numpy()
bins = reliability_bins(conf_top1, correct_top1, n_bins=10)
ece = expected_calibration_error(conf_top1, correct_top1, n_bins=10)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
centers = [(lo_ + hi_) / 2 for lo_, hi_, *_ in bins]
accs = [b[4] for b in bins]; counts = [b[2] for b in bins]
ax1.bar(centers, accs, width=0.09, alpha=0.75, label="accuracy in bin", edgecolor="k")
ax1.plot([0, 1], [0, 1], "k--", label="perfect calibration")
for x, a, n in zip(centers, accs, counts):
    if n: ax1.text(x, (a if a == a else 0) + 0.02, str(n), ha="center", fontsize=7)
ax1.set(xlabel="top-1 confidence", ylabel="Recall@1 (accuracy)", title=f"Reliability diagram (ECE = {ece:.3f})",
        xlim=(0, 1), ylim=(0, 1.05)); ax1.legend()
ax2.hist(lo.score_gap, bins=20, alpha=0.7, label=f"near-misses: top1 - correct (n={len(lo)})")
ax2.hist(right_margin, bins=20, alpha=0.5, label=f"correct: top1 - runner-up (n={len(right)})")
ax2.set(xlabel="score margin", ylabel="questions", title="How decisively was the top-1 chosen?"); ax2.legend()
plt.tight_layout(); plt.savefig(OUT_DIR / "calibration.png", dpi=160); plt.show()
display(pd.DataFrame(bins, columns=["lo", "hi", "n", "mean_conf", "accuracy"]).round(3))
''')
    nb.md(r"""
### Critical Analysis 2: what low Recall@1 / high MRR reveals about calibration
> *To finalise after the lab run, using the category table, score gaps and reliability diagram above.*

Points to cover in the final text:
1. **The model's ranking is better than its decisions.** The correct answer is often *in the list and near the top*.
   The error is in the final arg-max, not in understanding the passage, so a re-ranker or a tuned threshold could recover it.
2. **Small score margins = low-confidence decisions.** If the near-miss top-1 scores and margins are much lower than for correct
   answers, the scores carry useful uncertainty signal (ranking-calibrated) even if the absolute values are not probabilities.
3. **Absolute calibration (ECE, reliability diagram).** Span scores `P(start)·P(end)` are not normalised over all spans or
   over the null option. Say whether the model is **over-confident** (bars below the diagonal) or under-confident.
4. **Null-score calibration for SQuAD v2.** "Over-abstained" and "answered an unanswerable Q" cases show that the
   null score and span scores are on different scales. The standard fix is a **null-score threshold tuned on held-out data**.
   Boundary errors show that some "wrong" top-1 answers are partly a metric artefact of strict EM.
""")
    nb.md("## 6. Summary")
    nb.code(r'''
import json
summary = {
    "model": MODEL_ID, "n_questions": len(df), "top_k": TOP_K, "seed": SEED,
    "squad_top1": squad_scores.set_index("subset")[["EM", "F1"]].round(4).to_dict(),
    "rank_metrics_em_all": {k: round(v, 4) for k, v in metrics.loc[("EM (strict)", "All")].items()},
    "diminishing_returns": {"gain_rule_k": dr["gain_rule_k"], "coverage_rule_k": dr["coverage_rule_k"]},
    "low_r1_high_mrr_cases": int(len(lo)), "ece_top1": round(float(ece), 4),
}
(OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(json.dumps(summary, indent=2, default=float))
print("\nFiles:", *sorted(p.name for p in OUT_DIR.iterdir()), sep="\n  ")
''')
    return nb


# =========================================================================================
# PART B: Generative / RAG QA
# =========================================================================================
def build_part_b() -> NB:
    nb = NB()
    nb.md(r"""
# Part B: Generative / RAG QA on SQuAD v2.0 with LLM-as-a-Judge Evaluation
**NLP Applications, Assignment 1 (PS21)**, Pipeline B (3 marks) + Task 2 Part II (2 marks)

```
 question ──► Dense retriever (all-MiniLM-L6-v2, cosine) ──► top-3 passages from the knowledge base
                                                              (all 1,204 SQuAD v2 validation paragraphs)
                                         │
                                         ▼
           Generator LLM via Ollama (Llama-3.1-8B-Instruct), prompted to answer ONLY from the passages,
           otherwise reply exactly "Unanswerable"
                                         │
                                         ▼
                      final synthesised answer  /  "Unanswerable" flag
                                         │
                                         ▼
           Judge LLM (Qwen2.5-7B-Instruct, a different model family to limit self-preference bias)
             • Faithfulness: claim decomposition, then claim-by-claim verification against the passages
             • Answer Relevance: reverse-question similarity + a 1-5 rubric that penalises
               off-target, redundant and circular answers
```
""")
    nb.md("## 0. Setup")
    nb.code(SETUP_CELL)
    nb.code(r'''
# --- Configuration: every tunable value lives here. Override with environment variables. ---
from pathlib import Path

SEED         = 42
N_QUESTIONS  = int(os.environ.get("N_QUESTIONS_B", 150))   # balanced 50/50 (LLM calls are the slow part)
TOP_K_RETRIEVE = 3
CONTEXT_MODE = os.environ.get("CONTEXT_MODE", "retrieved")  # "retrieved" (real RAG) or "gold" (oracle ablation)
EMBED_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"

LLM_BACKEND  = os.environ.get("LLM_BACKEND", "ollama")       # "ollama" (recommended) or "hf" (transformers fallback)
OLLAMA_HOST  = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
if LLM_BACKEND == "ollama":
    GEN_MODEL   = os.environ.get("GEN_MODEL", "llama3.1:8b")
    JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "qwen2.5:7b")
else:
    GEN_MODEL   = os.environ.get("GEN_MODEL", "Qwen/Qwen2.5-3B-Instruct")
    JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "Qwen/Qwen2.5-3B-Instruct")
N_REVERSE_QUESTIONS = 3

PROJECT_DIR = Path(os.environ.get("PROJECT_DIR", Path.cwd()))
OUT_DIR = PROJECT_DIR / "outputs" / "partB"
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"backend={LLM_BACKEND} | generator={GEN_MODEL} | judge={JUDGE_MODEL} | context={CONTEXT_MODE}")
print("Outputs ->", OUT_DIR.resolve())
''')
    nb.md("## 1. Code\nThe modules are copied verbatim from `src/qa/`.")
    nb.module("text_norm", "SQuAD answer normalisation, EM, F1")
    nb.module("rank_metrics", "Recall@K / MRR, reused here to evaluate the retriever")
    nb.module("data", "SQuAD v2.0 loading and balanced sampling")
    nb.module("retrieval", "dense retriever over the SQuAD paragraphs")
    nb.module("llm", "Ollama / Hugging Face LLM client with an on-disk cache")
    nb.module("rag", "Pipeline B prompt and the Unanswerable contract")
    nb.module("judge", "LLM-as-a-Judge: Faithfulness and Answer Relevance")

    nb.md(r"""
## 2. LLM infrastructure (Ollama on the BITS Virtual Lab / Colab)
This cell is all the setup there is. It works on a fresh machine:
1. If Ollama is missing, it **installs it into `~/ollama`** (no root or sudo needed) from the official release.
2. It starts `ollama serve` in the background.
3. It downloads the generator and judge models the first time (about 5 GB each), with progress shown.

If Ollama can't be installed or started (e.g. no internet for the download), the notebook **falls back to the
Hugging Face backend** (`Qwen/Qwen2.5-3B-Instruct` through transformers). It prints a warning, so the run still completes.
""")
    nb.code(r'''
if LLM_BACKEND == "ollama":
    try:
        ensure_ollama([GEN_MODEL, JUDGE_MODEL], host=OLLAMA_HOST, log_path=str(OUT_DIR / "ollama_serve.log"))
    except Exception as e:
        print(f"\n!!! Ollama unavailable ({type(e).__name__}: {e})")
        print("!!! Falling back to the Hugging Face transformers backend.")
        LLM_BACKEND = "hf"
        GEN_MODEL = JUDGE_MODEL = "Qwen/Qwen2.5-3B-Instruct"

if LLM_BACKEND == "ollama":
    import requests
    print("\nModels served by Ollama:")
    for m in requests.get(f"{OLLAMA_HOST}/api/tags").json()["models"]:
        print(f"  {m['name']:<28} {m['size']/1e9:5.1f} GB  {m['details'].get('parameter_size','')} "
              f"{m['details'].get('quantization_level','')}")

gen_llm = LLM(GEN_MODEL, backend=LLM_BACKEND, host=OLLAMA_HOST, cache_path=OUT_DIR / "cache_generator.jsonl",
              max_new_tokens=128)
judge_llm = LLM(JUDGE_MODEL, backend=LLM_BACKEND, host=OLLAMA_HOST, cache_path=OUT_DIR / "cache_judge.jsonl",
                max_new_tokens=512)
print("\nSmoke test:", gen_llm.chat([{"role": "user", "content": "Reply with the single word: ready"}]))
''')

    nb.md("## 3. Data and knowledge base")
    nb.code(r'''
set_seed(SEED)
squad = load_squad_v2("validation")
kb = squad.drop_duplicates("context")[["title", "context"]].reset_index(drop=True)
ctx_to_idx = {c: i for i, c in enumerate(kb.context)}
print(f"Knowledge base: {len(kb)} unique paragraphs from {kb.title.nunique()} Wikipedia articles")

df = balanced_sample(squad, N_QUESTIONS, seed=SEED)
df["golds"] = df["golds"].apply(unique_golds)
df["gold_passage"] = df.context.map(ctx_to_idx)
display(describe(df))
''')
    nb.md(r"""
## 4. Retrieval step and its quality
Every SQuAD question was written about one specific paragraph. Retrieval is therefore scored as finding that
**gold paragraph**, using the from-scratch Recall@K and MRR from Part A. If retrieval misses it, the generator cannot answer
faithfully. On an answerable question it should then say "Unanswerable", which is a *retrieval* failure, not a generation failure.
""")
    nb.code(r'''
retriever = DenseRetriever(kb.context.tolist(), kb.title.tolist(), model_id=EMBED_MODEL)
hits = retriever.search(df.question.tolist(), k=10)
df["retrieved"] = [[j for j, _ in h[:TOP_K_RETRIEVE]] for h in hits]
ret_rels = [[int(j == g) for j, _ in h] for h, g in zip(hits, df.gold_passage)]
ret = {f"Recall@{k}": mean_recall_at_k(ret_rels, k) for k in (1, 3, 5, 10)}
ret["MRR@10"] = mean_reciprocal_rank(ret_rels, 10)
print("Retriever quality (finding the gold paragraph among", len(kb), "passages):")
display(pd.DataFrame([ret]).round(4))

if CONTEXT_MODE == "gold":
    df["context_used"] = df.context.apply(lambda c: format_context([c]))
else:
    df["context_used"] = df.retrieved.apply(
        lambda ids: format_context([kb.context[i] for i in ids], [kb.title[i] for i in ids]))
df["gold_in_context"] = [g in ids for g, ids in zip(df.gold_passage, df.retrieved)] if CONTEXT_MODE != "gold" else True
''')

    nb.md("## 5. Generation: final synthesised answers and Unanswerable flags")
    nb.code(r'''
import time, json
records, t0 = [], time.time()
for i, ex in enumerate(df.itertuples()):
    out = answer_question(gen_llm, ex.question, ex.context_used)
    records.append(out)
    if (i + 1) % 25 == 0 or i + 1 == len(df):
        print(f"  {i+1}/{len(df)} answered | {time.time()-t0:.0f}s | new LLM calls {gen_llm.n_calls}, cached {gen_llm.n_cache_hits}")
gen = pd.DataFrame(records, index=df.index)
df = pd.concat([df.drop(columns=[c for c in gen.columns if c in df.columns]), gen], axis=1)
df["em"] = [max_over_golds(exact_match, p, g) for p, g in zip(df.squad_pred, df.golds)]
df["f1"] = [max_over_golds(token_f1, p, g) for p, g in zip(df.squad_pred, df.golds)]
''')
    nb.md("### 5.1 Execution log: input context, generated response, Unanswerable flag (screenshot these)")
    nb.code(r'''
import textwrap

def log_case(i, ctx_chars=600):
    ex = df.loc[i]
    print("=" * 110)
    print(f"[{ex.id}] gold label: {'UNANSWERABLE' if ex.is_impossible else 'ANSWERABLE'} | "
          f"gold paragraph retrieved: {ex.gold_in_context}")
    print("QUESTION :", ex.question)
    print("CONTEXT  :", textwrap.shorten(ex.context_used, ctx_chars))
    print("RESPONSE :", ex.raw_answer)
    print("FLAG     :", "Unanswerable" if ex.unanswerable_flag else "answered")
    print("GOLD     :", ex.golds if ex.golds else "[NO_ANSWER]", f"| EM={ex.em:.0f} F1={ex.f1:.2f}")

for i in list(df.index[~df.is_impossible][:3]) + list(df.index[df.is_impossible][:3]):
    log_case(i)
''')
    nb.md("### 5.2 Answer quality against the gold labels (supporting numbers)")
    nb.code(r'''
abst = pd.crosstab(df.is_impossible.map({True: "truly unanswerable", False: "answerable"}),
                   df.unanswerable_flag.map({True: 'said "Unanswerable"', False: "gave an answer"}))
display(abst)
tp = (df.unanswerable_flag & df.is_impossible).sum()
prec = tp / max(df.unanswerable_flag.sum(), 1); rec = tp / max(df.is_impossible.sum(), 1)
print(f'"Unanswerable" flag: precision={prec:.3f} recall={rec:.3f}')
display(pd.DataFrame({
    "subset": ["All", "HasAns", "NoAns", "HasAns & gold passage retrieved"],
    "EM": [df.em.mean(), df[~df.is_impossible].em.mean(), df[df.is_impossible].em.mean(),
           df[~df.is_impossible & df.gold_in_context].em.mean()],
    "F1": [df.f1.mean(), df[~df.is_impossible].f1.mean(), df[df.is_impossible].f1.mean(),
           df[~df.is_impossible & df.gold_in_context].f1.mean()]}).round(4))
print("Note: EM/F1 punish correct but verbose generative answers ('It was founded in 1066' vs '1066'). "
      "This is one reason they are a poor fit for generative QA, and why we judge with an LLM below.")
df.drop(columns=["candidates"], errors="ignore").to_json(OUT_DIR / "rag_outputs.jsonl", orient="records", lines=True)
''')

    nb.md(r"""
## 6. LLM-as-a-Judge
### 6.1 Sanity check: does the judge catch known failure modes?
Before trusting the judge, we feed it four hand-made answers for one real question: a correct one, a **hallucinated**
one (fluent, but adds facts not in the context), a **fluent but off-target** one, and a **circular** one (restates the question).
A good judge must separate them on the right dimension.
""")
    nb.code(r'''
embed_fn = retriever.encode
probe = df[~df.is_impossible & df.gold_in_context].iloc[0]
gold = probe.golds[0]
probe_answers = {
    "correct":       gold,
    "hallucinated":  f"{gold}, and this was confirmed by a 2019 UNESCO report that is widely cited by historians.",
    "off-target":    f"This is a fascinating topic in {probe.title.replace('_', ' ')} that scholars have long debated, "
                     f"with many perspectives on its broader significance.",
    "circular":      f"The answer to '{probe.question}' is that {probe.question.rstrip('?').lower()}.",
}
print("QUESTION:", probe.question, "| GOLD:", gold)
rows = []
for kind, ans in probe_answers.items():
    f = faithfulness(judge_llm, probe.question, ans, probe.context_used, abstained=False)
    r = answer_relevance(judge_llm, embed_fn, probe.question, ans, abstained=False, n=N_REVERSE_QUESTIONS)
    rows.append({"case": kind, "answer": textwrap.shorten(ans, 80), "faithfulness": f["faithfulness"],
                 "reverse_sim": r["reverse_sim"], "rubric": r["rubric_score"],
                 "redundant/circular": r["redundant_or_circular"], "answer_relevance": r["answer_relevance"]})
sanity = pd.DataFrame(rows).round(3)
display(sanity)
sanity.to_csv(OUT_DIR / "judge_sanity_check.csv", index=False)
''')
    nb.md("### 6.2 Judge every RAG answer")
    nb.code(r'''
judged, t0 = [], time.time()
for i, ex in enumerate(df.itertuples()):
    f = faithfulness(judge_llm, ex.question, ex.answer, ex.context_used, abstained=ex.unanswerable_flag)
    r = answer_relevance(judge_llm, embed_fn, ex.question, ex.answer, abstained=ex.unanswerable_flag,
                         n=N_REVERSE_QUESTIONS)
    judged.append({**{k: f[k] for k in ("faithfulness", "n_claims", "n_supported")},
                   "verdicts": json.dumps(f["verdicts"]), **r,
                   "generated_questions": json.dumps(r["generated_questions"])})
    if (i + 1) % 25 == 0 or i + 1 == len(df):
        print(f"  {i+1}/{len(df)} judged | {time.time()-t0:.0f}s | new judge calls {judge_llm.n_calls}, cached {judge_llm.n_cache_hits}")
J = pd.DataFrame(judged, index=df.index)
df = pd.concat([df.drop(columns=[c for c in J.columns if c in df.columns]), J], axis=1)
df.to_json(OUT_DIR / "rag_judged.jsonl", orient="records", lines=True)
print("Saved", OUT_DIR / "rag_judged.jsonl")
''')

    nb.md("## 7. Final evaluation scores")
    nb.code(r'''
ans, abs_ = df[~df.unanswerable_flag], df[df.unanswerable_flag]
final = pd.DataFrame([
    {"metric": "Faithfulness (all responses)", "score": nanmean(df.faithfulness), "n": df.faithfulness.notna().sum()},
    {"metric": "Faithfulness (answered)", "score": nanmean(ans.faithfulness), "n": ans.faithfulness.notna().sum()},
    {"metric": "Faithfulness (Unanswerable replies: abstention justified)", "score": nanmean(abs_.faithfulness), "n": len(abs_)},
    {"metric": "Answer Relevance (combined)", "score": nanmean(ans.answer_relevance), "n": len(ans)},
    {"metric": "  - reverse-question similarity", "score": nanmean(ans.reverse_sim), "n": len(ans)},
    {"metric": "  - rubric score (1-5)", "score": nanmean(ans.rubric_score), "n": len(ans)},
    {"metric": "  - share flagged redundant/circular", "score": nanmean(ans.redundant_or_circular.astype(float)), "n": len(ans)},
    {"metric": "  - share missing the core question", "score": nanmean((~ans.addresses_core_question.astype(bool)).astype(float)), "n": len(ans)},
]).round(4)
display(final)
final.to_csv(OUT_DIR / "final_scores.csv", index=False)

by = df.assign(label=df.is_impossible.map({True: "truly unanswerable", False: "answerable"}),
               reply=df.unanswerable_flag.map({True: "Unanswerable", False: "answered"}))
display(by.groupby(["label", "reply"]).agg(n=("id", "size"), faithfulness=("faithfulness", "mean"),
                                           answer_relevance=("answer_relevance", "mean"), F1=("f1", "mean")).round(3))
''')
    nb.code(r'''
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
axes[0].hist(ans.faithfulness.dropna(), bins=10, range=(0, 1), edgecolor="k")
axes[0].set(title="Faithfulness of answered questions", xlabel="supported claims / claims", ylabel="answers")
axes[1].hist(ans.answer_relevance.dropna(), bins=10, range=(0, 1), edgecolor="k", color="tab:orange")
axes[1].set(title="Answer Relevance (combined)", xlabel="score")
axes[2].scatter(ans.f1, ans.faithfulness, alpha=0.5)
axes[2].set(title="Faithfulness vs SQuAD F1 (answered)", xlabel="token F1 vs gold", ylabel="faithfulness")
plt.tight_layout(); plt.savefig(OUT_DIR / "judge_scores.png", dpi=160); plt.show()

from scipy.stats import spearmanr
pairs = [("faithfulness", "f1"), ("answer_relevance", "f1"), ("reverse_sim", "rubric_score")]
for a, b in pairs:
    s = ans[[a, b]].dropna()
    if len(s) > 3:
        rho, p = spearmanr(s[a], s[b]); print(f"Spearman({a}, {b}) = {rho:.3f} (p={p:.3g}, n={len(s)})")
''')
    nb.md("### 7.1 Failure cases the judge flagged (for the write-up)")
    nb.code(r'''
cols = ["question", "golds", "answer", "faithfulness", "answer_relevance", "rubric_reason"]
print("Least faithful answered responses (possible hallucinations):")
display(ans.sort_values("faithfulness").head(5)[cols])
print("Least relevant answered responses:")
display(ans.sort_values("answer_relevance").head(5)[cols])
print("Unjustified abstentions (judge says the answer WAS in the context):")
display(abs_[abs_.faithfulness == 0].head(5)[["question", "golds", "is_impossible", "gold_in_context"]])
''')

    nb.md(r"""
## 8. (Optional, recommended) Do the metrics agree with human judgement?
The assignment's objective asks how well the metrics **correlate with human judgement**. The cell exports 30 answered
responses to `human_eval.csv`. Each teammate fills `human_faithful` (0/1) and `human_relevance` (1-5) **without looking at the
judge scores**. Re-running the cell then reports the Spearman correlation for the judge metrics and for EM/F1.
""")
    nb.code(r'''
HUMAN = OUT_DIR / "human_eval.csv"
if not HUMAN.exists():
    sample = ans.sample(min(30, len(ans)), random_state=SEED)
    sample.assign(human_faithful="", human_relevance="")[
        ["id", "question", "context_used", "answer", "human_faithful", "human_relevance"]].to_csv(HUMAN, index=False)
    print(f"Wrote {HUMAN}. Fill the two human_* columns, save it, and re-run this cell.")
else:
    h = pd.read_csv(HUMAN).dropna(subset=["human_faithful", "human_relevance"])
    m = h.merge(df[["id", "faithfulness", "answer_relevance", "rubric_score", "reverse_sim", "em", "f1"]], on="id")
    rows = []
    for human, metric_cols in [("human_faithful", ["faithfulness", "em", "f1"]),
                               ("human_relevance", ["answer_relevance", "rubric_score", "reverse_sim", "f1"])]:
        for c in metric_cols:
            rho, p = spearmanr(m[human], m[c]); rows.append({"human": human, "metric": c, "spearman": rho, "p": p, "n": len(m)})
    display(pd.DataFrame(rows).round(3))
''')
    nb.md(r"""
## 9. Analysis
> *To finalise after the lab run, using the tables above.*

* **Pipeline behaviour.** Look at the abstention precision and recall, and how often a retrieval miss turned into a (correct) "Unanswerable".
* **Faithfulness.** What share of answered responses is fully grounded? Which kinds of hallucination appear (added detail, outside knowledge)?
  How does a justified abstention differ from an over-cautious one?
* **Answer Relevance.** Does reverse-question similarity rate fluent off-target answers too highly? The sanity-check table shows this. The rubric adds
  the explicit penalties for redundancy and missing the core question.
* **Metric failures and biases.** Cover these:
  * EM/F1 under-rate correct but verbose answers.
  * The LLM judge is biased towards verbose or self-similar text, and it is sensitive to the prompt.
  * The embedding score cannot see repetition.
  * Using a judge from a different model family reduces self-preference bias.
* **Human correlation** (section 8), if done.
""")
    nb.md("## 10. Summary")
    nb.code(r'''
summary = {"generator": GEN_MODEL, "judge": JUDGE_MODEL, "backend": LLM_BACKEND, "context_mode": CONTEXT_MODE,
           "n_questions": len(df), "retrieval": {k: round(v, 4) for k, v in ret.items()},
           "unanswerable_flag": {"precision": round(float(prec), 4), "recall": round(float(rec), 4)},
           "final_scores": dict(zip(final.metric, final.score))}
(OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(json.dumps(summary, indent=2, default=float))
''')
    return nb


if __name__ == "__main__":
    build_part_a().save(ROOT / "PartA_Extractive_QA.ipynb")
    build_part_b().save(ROOT / "PartB_RAG_QA.ipynb")
