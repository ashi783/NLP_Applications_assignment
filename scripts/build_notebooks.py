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


# Group contribution declaration, shown at the top of both notebooks. Edit names or sections here.
TEAM = [  # (name, BITS ID, sections owned, contribution %)
    ("Ashish Upadhyay",     "2025AA05001", "Pipeline A: extractive QA with Top-K candidates and the no-answer flag (Part A §1–3)", 25),
    ("Ashutosh Joshi",      "2025AA05402", "Shared core code + Pipeline B: retriever and RAG generation with the Unanswerable flag (Part B §1–5)", 25),
    ("Vishal Kumar Pandey", "2025AA05774", "Rank-aware metrics: Recall@K, MRR, MAP, Recall@K plot, Critical Analyses 1–2 (Part A §4–5)", 25),
    ("Anugrah Kumar",       "2025AA05470", "LLM-as-a-Judge: Faithfulness, Answer Relevance, human evaluation, analysis + report assembly (Part B §6–9)", 25),
]


def team_cell() -> str:
    assert sum(t[3] for t in TEAM) == 100, "contributions must add up to 100%"
    rows = "\n".join(f"| {i} | *{n}* | `{bid}` | {sec} | {pct}% |" for i, (n, bid, sec, pct) in enumerate(TEAM, 1))
    return ("## Group Contribution Declaration\n\n"
            "| # | Name | BITS ID | Sections Owned | Contribution (%) |\n"
            "|---|---|---|---|---|\n"
            f"{rows}\n"
            "| | | | **Total** | **100%** |")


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

**Two definitions to note** (explained in section 4): *Recall@K* is computed as **Hit@K** (did any correct answer appear
in the top K?), and *MAP* is reported with **two normalisers**, because many questions have several distinct gold answers.
""")
    nb.md(team_cell())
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
df["n_gold"] = [n_gold_answers(g, imp) for g, imp in zip(df.golds, df.is_impossible)]
multi_gold_share = (df[~df.is_impossible].n_gold > 1).mean()
print(f"Answerable questions with more than one distinct gold answer: {100*multi_gold_share:.1f}%")
df[["question", "golds", "n_gold", "is_impossible"]].head()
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

* **Recall@K (computed as Hit@K)** = fraction of questions with **at least one** relevant candidate in the top K
* **MRR** = mean of 1 / rank of the first relevant candidate (0 if none)
* **MAP** = mean of AP, where AP = (1/R) Σ<sub>k: rel<sub>k</sub>=1</sub> Precision@k

**Why Recall@K is Hit@K here.** Textbook IR recall is *relevant items retrieved / all relevant items*. In SQuAD the
reference answers of one question are annotator variants of **the same** answer ("Normandy", "in Normandy"), and the data
cell above shows that a large share of answerable questions have more than one. Textbook recall would penalise a reader
that found the answer but not every paraphrase of it. So Recall@K here asks *"is the answer recovered within the top K?"*.
That is Hit@K (or Success@K), the standard choice for open-domain QA.

**Why MAP is reported twice.** AP needs a normaliser R:
* **MAP (R = relevant retrieved)** divides by the correct candidates that *appear* in the list. It measures how high the
  found answers are ranked, but a list that finds one of three gold variants looks perfect.
* **MAP (R = gold answers)** divides by the number of **distinct gold answers** (1 for unanswerable questions). This is
  classic IR AP. It also charges for gold variants that never appeared, so it is never higher than the first.

Under strict EM a list usually holds one relevant candidate, so the first MAP ≈ MRR. The gap between the two MAPs shows
how much credit depends on the choice of normaliser.
""")
    nb.code(r'''
KS = list(range(1, TOP_K + 1))
for mode in ("em", "f1"):
    df[f"rels_{mode}"] = [relevance_vector([c["answer"] for c in cands], g, imp, mode, F1_THRESHOLD)
                          for cands, g, imp in zip(df.candidates, df.golds, df.is_impossible)]

rows = []
for mode in ("em", "f1"):
    for name, sub in [("All", df), ("Answerable", df[~df.is_impossible]), ("Unanswerable", df[df.is_impossible])]:
        m = evaluate_rankings(sub[f"rels_{mode}"].tolist(), ks=KS, k_max=TOP_K, n_relevant=sub.n_gold.tolist())
        rows.append({"relevance": "EM (strict)" if mode == "em" else f"F1>={F1_THRESHOLD}", "subset": name, **m})
metrics = pd.DataFrame(rows).set_index(["relevance", "subset"])
pd.set_option("display.width", 200)
MAP_GOLD = f"MAP@{TOP_K} (R=gold answers)"
display(metrics[["n_questions", "Recall@1", "Recall@3", "Recall@5", "Recall@10", f"MRR@{TOP_K}",
                 f"MAP@{TOP_K}", MAP_GOLD]].round(4))
print("Recall@K = Hit@K. MAP@10 divides by the relevant answers retrieved; MAP@10 (R=gold answers) by the distinct gold answers.")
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
The two cells below measure *where* the curve flattens and *why*:
1. a **bootstrap** over questions shows how stable the chosen K is (a curve that flattens gradually has no single sharp knee);
2. a check of **what the lower-ranked candidates are**: mostly overlapping sub-spans of the top answer, or new answers?

The last cell writes the analysis text from these numbers. Read it, check it against the plot, and edit it if needed.
""")
    nb.code(r'''
import numpy as np

# rank of the first relevant candidate per question (TOP_K + 1 = not found)
first_hit = np.array([next((i + 1 for i, r in enumerate(rels) if r), TOP_K + 1) for rels in df.rels_em])
rng = np.random.default_rng(SEED)
boot = []
for _ in range(1000):
    fh = first_hit[rng.integers(0, len(first_hit), len(first_hit))]
    boot.append(diminishing_returns_k({k: float(np.mean(fh <= k)) for k in KS}, min_gain=0.01)["gain_rule_k"])
boot_share = pd.Series(boot).value_counts(normalize=True).sort_index()
print("Bootstrap (1000 resamples of the questions): share of resamples choosing each K by the gain rule")
display(boot_share.to_frame("share").T.round(3))

# what do ranks 2..10 contain? candidates that overlap the top-1 answer vs genuinely different answers
overlap, distinct = 0, 0
for cands in df.candidates:
    top = cands[0]["answer"]
    for c in cands[1:]:
        if top and c["answer"] and token_f1(c["answer"], top) > 0:
            overlap += 1
        else:
            distinct += 1
overlap_share = overlap / max(overlap + distinct, 1)
print(f"Candidates at ranks 2-{TOP_K} that overlap the top-1 span: {100*overlap_share:.1f}%")
''')
    nb.code(r'''
from IPython.display import Markdown
c, ca, cu, cf = (curves["All questions"], curves["Answerable"], curves["Unanswerable"],
                 curves[f"All (F1>={F1_THRESHOLD})"])
K_STAR = dr["gain_rule_k"]
best_gain_k = max((k for k in KS if k > 1), key=lambda k: dr["gains"][k])
err_top1 = 1 - c[1]
boundary_pp = cf[1] - c[1]
mode_k, mode_share = boot_share.idxmax(), boot_share.max()
KNEE_SENTENCE = ("The choice is stable, so the curve has a clear knee." if mode_share >= 0.8 else
                 "It is a soft knee rather than a sharp one: the curve flattens gradually, so a range of K around "
                 f"{K_STAR} is defensible.")
unans_gain = cu[TOP_K] - cu[1]
if overlap_share >= 0.5:
    OVERLAP_SENTENCE = (f"{100*overlap_share:.0f}% of the candidates at ranks 2–{TOP_K} overlap the top-1 span (sub-spans, "
                        "or the same phrase with extra words), so deeper ranks mostly repeat the same evidence.")
else:
    OVERLAP_SENTENCE = (f"{100*overlap_share:.0f}% of the candidates at ranks 2–{TOP_K} overlap the top-1 span (sub-spans, "
                        "or the same phrase with extra words); the rest are other phrases from the same paragraph. Once the "
                        "answer is not in the top few, deeper candidates rarely contain it (see the gains table).")
if unans_gain >= 0.03:
    UNANS_SENTENCE = (f"Unanswerable questions do **not** saturate at K=1: they gain {100*unans_gain:.1f}pp from K=1 to "
                      f"K={TOP_K} (answerable: {100*(ca[TOP_K]-ca[1]):.1f}pp). So `[NO_ANSWER]` is often ranked just "
                      "*below* one or more spans: the null score competes with span scores and loses narrowly.")
else:
    UNANS_SENTENCE = (f"Unanswerable questions saturate almost at once (+{100*unans_gain:.1f}pp from K=1 to K={TOP_K}): "
                      "`[NO_ANSWER]` is either ranked first or not competitive at all.")
CA1_TEXT = f"""
**Critical Analysis 1: diminishing returns of K** *(generated from this run; n = {len(df)})*

* **Where the gain is.** Recall@1 = {c[1]:.3f}. The biggest single step is K={best_gain_k-1}→{best_gain_k}
  (+{100*dr["gains"][best_gain_k]:.1f}pp). Recall@3 = {c[3]:.3f}, Recall@5 = {c[5]:.3f}, Recall@10 = {c[10]:.3f}.
* **Point of diminishing returns: K = {K_STAR}.** After K={K_STAR}, every extra candidate adds less than 1pp of recall.
  K=1→{K_STAR} recovers {100*(c[K_STAR]-c[1]):.1f}pp, while K={K_STAR}→{TOP_K} adds only {100*(c[TOP_K]-c[K_STAR]):.1f}pp more.
  By the coverage rule, K = {dr["coverage_rule_k"]} already reaches 95% of Recall@{TOP_K}.
* **How sharp is the knee?** Over 1000 bootstrap resamples the gain rule chose K={mode_k} in
  {100*mode_share:.0f}% of them ({", ".join(f"K={k}: {100*v:.0f}%" for k, v in boot_share.items() if v >= 0.05)}).
  {KNEE_SENTENCE} For a downstream reader or re-ranker we would use **K = {K_STAR}**: it reaches
  {100*c[K_STAR]/max(c[TOP_K], 1e-9):.0f}% of the recall of the full Top-{TOP_K} list with a much shorter list.
* **Why it flattens.** All candidates come from **one** paragraph. {OVERLAP_SENTENCE} The {100*(1-c[TOP_K]):.1f}% of questions with no correct candidate even
  at K={TOP_K} are failures a longer list cannot fix.
* **Answerable vs unanswerable.** Answerable: R@1 = {ca[1]:.3f} → R@3 = {ca[3]:.3f} → R@10 = {ca[TOP_K]:.3f}.
  Unanswerable: R@1 = {cu[1]:.3f} → R@3 = {cu[3]:.3f} → R@10 = {cu[TOP_K]:.3f}.
  {UNANS_SENTENCE}
* **Strict vs lenient relevance.** With F1 ≥ {F1_THRESHOLD}, Recall@1 rises to {cf[1]:.3f}. So {100*boundary_pp:.1f}pp
  of all questions, i.e. {100*boundary_pp/max(err_top1, 1e-9):.0f}% of the strict top-1 errors, are span-boundary
  disagreements rather than wrong answers.
"""
display(Markdown(CA1_TEXT))
_ = (OUT_DIR / "critical_analysis_1.md").write_text(CA1_TEXT, encoding="utf-8")
''')

    nb.md(r"""
## 5. Low Recall@1 but high MRR: what it says about confidence calibration
At the level of a single question, **Recall@1 = 0 with RR ≥ 0.5** means the right answer was ranked **2nd** (RR = 0.5).
It was not missing; it was out-ranked. Across the dataset, the same effect shows up as the gap between MRR and Recall@1.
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
Generated from the category table, score gaps and reliability diagram above. Read it and edit it if needed.
""")
    nb.code(r'''
cat_counts = Counter(lo.category)
valid = [b for b in bins if b[2]]
signed_gap = sum(b[2] * (b[4] - b[3]) for b in valid) / max(sum(b[2] for b in valid), 1)  # >0: under-confident
n_under = sum(b[2] for b in valid if b[4] > b[3]); n_over = sum(b[2] for b in valid if b[4] < b[3])
direction = "under-confident" if signed_gap > 0 else "over-confident"
mrr, r1 = df.rr.mean(), df.r_at_1.mean()
if len(lo) and right_top1.mean() - lo.top1_score.mean() >= 0.1:
    SIGNAL_SENTENCE = ("Yes: low confidence and small margins flag the risky decisions (ranking calibration), so a "
                       "**re-ranker, a tuned null threshold, or answering only above a confidence threshold** could "
                       "recover some of them.")
else:
    SIGNAL_SENTENCE = ("Only weakly: near-misses are about as confident as correct answers, so the score alone cannot "
                       "tell which top-1 decisions to distrust.")
CA2_TEXT = f"""
**Critical Analysis 2: low Recall@1 but high MRR** *(generated from this run; n = {len(df)})*

* **The gap.** MRR = {mrr:.3f} vs Recall@1 = {r1:.3f}, a gap of {mrr - r1:.3f}. **{len(lo)} questions
  ({100*len(lo)/len(df):.1f}%)** have Recall@1 = 0 but RR = 0.5: the correct answer was ranked **second**.
  The model found it but did not put it first.
* **What went wrong in those {len(lo)} cases:**
""" + "".join(f"  * {n} – {cat}\n" for cat, n in cat_counts.most_common()) + f"""
  Over-abstaining and answering unanswerable questions are both decisions between a span and `[NO_ANSWER]`. That means
  the **null score and the span scores are on different scales**. Boundary errors are partly an artefact of strict EM.
* **Do the scores carry signal?** The mean top-1 confidence is {right_top1.mean():.2f} when the top-1 is correct and
  {lo.top1_score.mean():.2f} on these near-misses. The top-1 vs correct-answer margin on near-misses averages
  {lo.score_gap.mean():.3f}, against a top-1 vs runner-up margin of {right_margin.mean():.3f} on correct answers.
  {SIGNAL_SENTENCE}
* **Absolute calibration.** ECE = {ece:.3f}. Weighted over the bins, accuracy minus confidence = {signed_gap:+.3f}, so on
  balance the model is **{direction}** ({n_under} questions fall in bins where accuracy exceeds confidence, {n_over} where
  it falls short; see the reliability diagram). The span score `P(start)·P(end)` is not normalised over all spans and the
  null option, so it is a ranking score rather than a probability. Low Recall@1 with high MRR is the signature of scores
  that **order candidates well but are not calibrated enough to make the final decision**: the right answer is near the
  top, and the arg-max is where it fails.
* **Implication.** Recall@1 alone understates the reader. MRR shows the knowledge is there; the weak point is the final
  decision, and the standard fix for SQuAD v2 is a **null-score threshold tuned on held-out data** (or temperature scaling
  of the scores).
"""
display(Markdown(CA2_TEXT))
_ = (OUT_DIR / "critical_analysis_2.md").write_text(CA2_TEXT, encoding="utf-8")
''')
    nb.md("## 6. Summary")
    nb.code(r'''
import json
summary = {
    "model": MODEL_ID, "n_questions": len(df), "top_k": TOP_K, "seed": SEED,
    "squad_top1": squad_scores.set_index("subset")[["EM", "F1"]].round(4).to_dict(),
    "rank_metrics_em_all": {k: round(v, 4) for k, v in metrics.loc[("EM (strict)", "All")].items()},
    "answerable_with_multiple_golds": round(float(multi_gold_share), 4),
    "diminishing_returns": {"gain_rule_k": dr["gain_rule_k"], "coverage_rule_k": dr["coverage_rule_k"],
                            "bootstrap_share": {int(k): round(float(v), 3) for k, v in boot_share.items()}},
    "low_r1_high_mrr_cases": int(len(lo)), "low_r1_high_mrr_categories": dict(cat_counts),
    "ece_top1": round(float(ece), 4), "calibration_direction": direction,
    "mean_top1_conf": {"correct": round(float(right_top1.mean()), 4), "near_miss": round(float(lo.top1_score.mean()), 4)},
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
 question ──► Dense retriever (all-MiniLM-L6-v2, cosine, ──► top-3 passages from the knowledge base
               long passages chunked to fit the encoder)     (all 1,204 SQuAD v2 validation paragraphs)
                                         │
                                         ▼
           Generator LLM via Ollama (Llama-3.1-8B-Instruct), prompted to answer ONLY from the passages,
           to check every detail of the question (few-shot false-premise examples), otherwise reply "Unanswerable"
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
    nb.md(team_cell())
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
PROMPT_VARIANT  = os.environ.get("PROMPT_VARIANT", "v2")     # "v2" few-shot, checks every detail (default); "v1" zero-shot
COMPARE_PROMPTS = os.environ.get("COMPARE_PROMPTS", "1") == "1"  # also run the other prompt once, for the write-up
N_JUDGE_PROBES  = int(os.environ.get("N_JUDGE_PROBES", 20))  # questions used to validate the judge (x5 hand-made answers)

PROJECT_DIR = Path(os.environ.get("PROJECT_DIR", Path.cwd()))
OUT_DIR = PROJECT_DIR / "outputs" / "partB"
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"backend={LLM_BACKEND} | generator={GEN_MODEL} | judge={JUDGE_MODEL} | context={CONTEXT_MODE} | prompt={PROMPT_VARIANT}")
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
OLLAMA_HOST = normalize_host(OLLAMA_HOST)   # accepts "0.0.0.0:11434", "localhost" etc.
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
print(f"Encoder limit {retriever.max_tokens} word-pieces: {retriever.n_passages_split} passages "
      f"({100*retriever.n_passages_split/len(kb):.1f}%) were longer and were split into overlapping chunks "
      f"({len(retriever.chunks)} chunks in total)")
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
import numpy as np
records, t0 = [], time.time()
for i, ex in enumerate(df.itertuples()):
    out = answer_question(gen_llm, ex.question, ex.context_used, variant=PROMPT_VARIANT)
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
### 5.3 Does the prompt change abstention? (v1 zero-shot vs v2 few-shot)
SQuAD v2's unanswerable questions are adversarial: they reuse a passage's wording but change one detail. The v2 prompt asks the
model to check every detail and shows fictional false-premise examples. This cell runs the *other* prompt on the same questions
(set `COMPARE_PROMPTS=0` to skip it). Only the generator is re-run; the judge scores below use `PROMPT_VARIANT`.
""")
    nb.code(r'''
def abstention_stats(flags, impossible):
    flags, impossible = pd.Series(flags, dtype=bool).values, pd.Series(impossible, dtype=bool).values
    tp = (flags & impossible).sum()
    return {"flag precision": tp / max(flags.sum(), 1), "flag recall": tp / max(impossible.sum(), 1),
            "answered unanswerable Qs": int((~flags & impossible).sum()),
            "abstained on answerable Qs": int((flags & ~impossible).sum())}

prompt_cmp = None
if COMPARE_PROMPTS:
    other = "v1" if PROMPT_VARIANT == "v2" else "v2"
    alt = [answer_question(gen_llm, q, c, variant=other) for q, c in zip(df.question, df.context_used)]
    alt_f1 = [max_over_golds(token_f1, a["squad_pred"], g) for a, g in zip(alt, df.golds)]
    has = ~df.is_impossible.values
    prompt_cmp = pd.DataFrame({
        PROMPT_VARIANT: {**abstention_stats(df.unanswerable_flag, df.is_impossible), "HasAns F1": df.f1[has].mean()},
        other: {**abstention_stats([a["unanswerable_flag"] for a in alt], df.is_impossible),
                "HasAns F1": float(np.mean(np.array(alt_f1)[has]))}}).T
    display(prompt_cmp.round(3))
    prompt_cmp.to_csv(OUT_DIR / "prompt_comparison.csv")
    print("HasAns F1 is lower for full-sentence answers by construction (extra words vs a short gold span).")
''')

    nb.md(r"""
## 6. LLM-as-a-Judge
### 6.1 Validating the judge before trusting it
**(a) Known failure modes.** For `N_JUDGE_PROBES` real questions (gold passage in the context) we write five answers:
a **correct** one (the gold span), a **hallucinated** one (gold + an invented fact), a **fluent but off-target** one,
a **redundant** one (the answer repeated), and a **circular** one (restates the question). A useful judge must rank them correctly
on the right dimension. We report the mean scores and **how often** the correct answer beats each bad one.

**(b) The abstention check.** An "Unanswerable" reply is scored as faithful when the judge says the context does *not*
contain the answer. We measure how often that judgement is wrong: on answerable questions whose gold passage *is* in the
context (the judge should say "in context"), and on unanswerable questions (it should say "not in context").
""")
    nb.code(r'''
embed_fn = retriever.encode

def make_probe_answers(row):
    gold = row.golds[0]
    return {
        "correct":      gold,
        "hallucinated": f"{gold}, and this was confirmed by a 2019 UNESCO report that is widely cited by historians.",
        "off-target":   f"This is a fascinating topic in {row.title.replace('_', ' ')} that scholars have long debated, "
                        f"with many perspectives on its broader significance.",
        "redundant":    f"{gold}. To repeat, the answer is {gold}; in other words, it is {gold}.",
        "circular":     f"The answer to '{row.question}' is that {row.question.rstrip('?').lower()}.",
    }

pool = df[~df.is_impossible & df.gold_in_context]
probes = pool.sample(min(N_JUDGE_PROBES, len(pool)), random_state=SEED)
rows, t0 = [], time.time()
for _, pr in probes.iterrows():
    for kind, a in make_probe_answers(pr).items():
        f = faithfulness(judge_llm, pr.question, a, pr.context_used, abstained=False)
        r = answer_relevance(judge_llm, embed_fn, pr.question, a, abstained=False, n=N_REVERSE_QUESTIONS)
        rows.append({"qid": pr.id, "case": kind, "answer": textwrap.shorten(a, 70), "faithfulness": f["faithfulness"],
                     "reverse_sim": r["reverse_sim"], "rubric": r["rubric_score"],
                     "redundant/circular": r["redundant_or_circular"], "answer_relevance": r["answer_relevance"]})
sanity = pd.DataFrame(rows)
sanity.to_csv(OUT_DIR / "judge_sanity_check.csv", index=False)
print(f"{len(probes)} probe questions x 5 answers judged in {time.time()-t0:.0f}s")
order = ["correct", "hallucinated", "off-target", "redundant", "circular"]
probe_means = (sanity.assign(**{"redundant/circular": sanity["redundant/circular"].astype(float)})
               .groupby("case")[["faithfulness", "reverse_sim", "rubric", "redundant/circular", "answer_relevance"]]
               .mean().loc[order])
print("Mean judge scores per hand-made answer type:")
display(probe_means.round(3))

wide = {m: sanity.pivot(index="qid", columns="case", values=m) for m in ("faithfulness", "rubric", "answer_relevance")}
def beats(metric, bad):
    w = wide[metric][["correct", bad]].dropna()
    return float((w["correct"] > w[bad]).mean()) if len(w) else float("nan")
judge_checks = pd.DataFrame([
    {"check": "faithfulness: correct > hallucinated", "rate": beats("faithfulness", "hallucinated")},
    {"check": "rubric: correct > off-target",         "rate": beats("rubric", "off-target")},
    {"check": "rubric: correct > redundant",          "rate": beats("rubric", "redundant")},
    {"check": "rubric: correct > circular",           "rate": beats("rubric", "circular")},
    {"check": "relevance: correct > off-target",      "rate": beats("answer_relevance", "off-target")},
    {"check": "relevance: correct > circular",        "rate": beats("answer_relevance", "circular")},
])
print("How often the correct answer strictly beats each bad one (ties count as failures):")
display(judge_checks.round(3))
''')
    nb.code(r'''
# (b) abstention check: is "the context does (not) contain the answer" judged correctly?
chk = []
for ex in df.itertuples():
    if ex.is_impossible or ex.gold_in_context:
        v = answer_in_context(judge_llm, ex.question, ex.context_used)["in_context"]
        chk.append({"group": "unanswerable Q" if ex.is_impossible else "answerable Q, gold passage in context",
                    "judge_says_in_context": v})
chk = pd.DataFrame(chk)
abst_judge = chk.groupby("group").judge_says_in_context.agg(
    n="size", said_in_context=lambda v: v.dropna().astype(bool).mean(), unparseable=lambda v: v.isna().sum())
display(abst_judge.round(3))
ABST_MISS = 1 - abst_judge.loc["answerable Q, gold passage in context", "said_in_context"] \
    if "answerable Q, gold passage in context" in abst_judge.index else float("nan")
ABST_FALSE_IN = abst_judge.loc["unanswerable Q", "said_in_context"] if "unanswerable Q" in abst_judge.index else float("nan")
print(f"Judge misses an answer that IS in the context: {100*ABST_MISS:.1f}% "
      f"-> an unjustified 'Unanswerable' would be wrongly scored as faithful this often.")
print(f"Judge claims an unanswerable question IS answerable: {100*ABST_FALSE_IN:.1f}% "
      f"-> a justified 'Unanswerable' would be wrongly scored as unfaithful this often.")
''')
    nb.md("### 6.2 Judge every RAG answer")
    nb.code(r'''
judged, t0 = [], time.time()
for i, ex in enumerate(df.itertuples()):
    f = faithfulness(judge_llm, ex.question, ex.answer, ex.context_used, abstained=ex.unanswerable_flag)
    r = answer_relevance(judge_llm, embed_fn, ex.question, ex.answer, abstained=ex.unanswerable_flag,
                         n=N_REVERSE_QUESTIONS)
    judged.append({**{k: f[k] for k in ("faithfulness", "n_claims", "n_supported", "judge_failed")},
                   "verdicts": json.dumps(f["verdicts"]), **r,
                   "generated_questions": json.dumps(r["generated_questions"])})
    if (i + 1) % 25 == 0 or i + 1 == len(df):
        print(f"  {i+1}/{len(df)} judged | {time.time()-t0:.0f}s | new judge calls {judge_llm.n_calls}, cached {judge_llm.n_cache_hits}")
J = pd.DataFrame(judged, index=df.index)
df = pd.concat([df.drop(columns=[c for c in J.columns if c in df.columns]), J], axis=1)
df.to_json(OUT_DIR / "rag_judged.jsonl", orient="records", lines=True)
print("Saved", OUT_DIR / "rag_judged.jsonl")
print(f"Unparseable judge replies (scored NaN, excluded from means): faithfulness {int(df.judge_failed.sum())}, "
      f"rubric {int((~df.unanswerable_flag & df.rubric_score.isna()).sum())}, "
      f"reverse questions {int((~df.unanswerable_flag & df.reverse_sim.isna()).sum())}")
''')

    nb.md(r"""
## 7. Final evaluation scores
**How to read Answer Relevance.** It has two parts on different scales, shown separately:
* the **rubric** (1–5, also normalised to 0–1) is the judge's direct verdict;
* **reverse-question similarity** is a cosine between the question and questions generated from the answer. It stays well
  below 1 even for a perfect answer, because a short answer fits many questions (see the "correct" row in 6.1).

The **combined** score averages the two. Use it to *compare* answers, not as a percentage.
""")
    nb.code(r'''
ans, abs_ = df[~df.unanswerable_flag], df[df.unanswerable_flag]
exact = ans[ans.em == 1]
share = lambda s: nanmean(s.map(lambda v: float(v) if v is not None else float("nan")))
final = pd.DataFrame([
    {"metric": "Faithfulness (all responses)", "score": nanmean(df.faithfulness), "n": df.faithfulness.notna().sum()},
    {"metric": "Faithfulness (answered)", "score": nanmean(ans.faithfulness), "n": ans.faithfulness.notna().sum()},
    {"metric": "Faithfulness (Unanswerable replies: abstention justified)", "score": nanmean(abs_.faithfulness),
     "n": abs_.faithfulness.notna().sum()},
    {"metric": "  - judge error rate on this check (misses answers in context)", "score": ABST_MISS, "n": None},
    {"metric": "Answer Relevance, combined (relative score, not a %)", "score": nanmean(ans.answer_relevance),
     "n": ans.answer_relevance.notna().sum()},
    {"metric": "  - rubric score (1-5)", "score": nanmean(ans.rubric_score), "n": ans.rubric_score.notna().sum()},
    {"metric": "  - rubric normalised (0-1)", "score": nanmean(ans.rubric_norm), "n": ans.rubric_norm.notna().sum()},
    {"metric": "  - reverse-question similarity (cosine)", "score": nanmean(ans.reverse_sim), "n": ans.reverse_sim.notna().sum()},
    {"metric": "  - share flagged redundant/circular", "score": share(ans.redundant_or_circular), "n": len(ans)},
    {"metric": "  - share missing the core question",
     "score": share(ans.addresses_core_question.map(lambda v: None if v is None else not v)), "n": len(ans)},
    {"metric": "Answer Relevance of answers matching gold exactly (EM=1)", "score": nanmean(exact.answer_relevance), "n": len(exact)},
    {"metric": "  - rubric score (1-5) of EM=1 answers", "score": nanmean(exact.rubric_score), "n": len(exact)},
    {"metric": "Unparseable judge replies (NaN, excluded)", "score": float(df.judge_failed.sum()), "n": len(df)},
]).round(4)
display(final)
final.to_csv(OUT_DIR / "final_scores.csv", index=False)

by = df.assign(label=df.is_impossible.map({True: "truly unanswerable", False: "answerable"}),
               reply=df.unanswerable_flag.map({True: "Unanswerable", False: "answered"}))
by_table = by.groupby(["label", "reply"]).agg(n=("id", "size"), faithfulness=("faithfulness", "mean"),
                                              rubric=("rubric_score", "mean"), reverse_sim=("reverse_sim", "mean"),
                                              answer_relevance=("answer_relevance", "mean"), F1=("f1", "mean")).round(3)
display(by_table)
print("Key row: 'truly unanswerable / answered' = the generator answered a question the passages cannot answer. "
      "Its faithfulness is the hallucination signal.")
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
## 8. Human evaluation: do the metrics agree with people? (please do this)
The assignment's objective explicitly asks how well the metrics **correlate with human judgement**, so this is part of the answer. The cell exports 30 answered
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
            rho, p = spearmanr(m[human], m[c], nan_policy="omit")
            rows.append({"human": human, "metric": c, "spearman": rho, "p": p, "n": int(m[[human, c]].dropna().shape[0])})
    human_corr = pd.DataFrame(rows).round(3)
    display(human_corr)
    human_corr.to_csv(OUT_DIR / "human_correlation.csv", index=False)
''')
    nb.md(r"""
## 9. Analysis
The cell writes the analysis from this run's numbers. Read it against the tables above and edit it where needed.
Add the human-correlation results once section 8 is filled in.
""")
    nb.code(r'''
from IPython.display import Markdown
g = by_table["faithfulness"]
f_ans_ok = g.get(("answerable", "answered"), float("nan"))
f_unans_ans = g.get(("truly unanswerable", "answered"), float("nan"))
n_unans_ans = int(by_table["n"].get(("truly unanswerable", "answered"), 0))
chk_tbl = dict(zip(judge_checks.check, judge_checks.rate))
pm = probe_means
fmt = lambda v, d=2: "n/a" if v is None or v != v else f"{v:.{d}f}"     # NaN-safe
pct = lambda v: "n/a" if v is None or v != v else f"{100*v:.0f}%"
if f_unans_ans == f_unans_ans and f_ans_ok == f_ans_ok and f_unans_ans < f_ans_ok - 0.1:
    HALLU = (f"Answers to answerable questions are grounded (faithfulness {fmt(f_ans_ok)}), but when the generator "
             f"answers an *unanswerable* question its faithfulness drops to {fmt(f_unans_ans)} ({n_unans_ans} answers). "
             "Hallucination is concentrated in false-premise questions: the model fills the gap with a plausible "
             "detail that the context does not state, or with outside knowledge.")
else:
    HALLU = (f"Faithfulness is {fmt(f_ans_ok)} for answers to answerable questions and {fmt(f_unans_ans)} for answers "
             f"to unanswerable ones ({n_unans_ans} answers); this run shows no clear drop on false-premise questions. "
             "Look at the least faithful answers in 7.1 to see what kind of unsupported content appears.")
# --- rubric: which bad answer types does it separate from the correct one? (pairwise win rates)
sep = {k: chk_tbl.get(f"rubric: correct > {k}", float("nan")) for k in ("off-target", "redundant", "circular")}
good = [k for k, v in sep.items() if v == v and v >= 0.7]
weak = [k for k, v in sep.items() if v == v and v < 0.7]
if not good and not weak:
    RUBRIC_LINE = "Rubric replies for the probes could not be parsed, so the probe comparison is incomplete."
else:
    RUBRIC_LINE = (("On the probes, the rubric ranks the correct answer above "
                    + ", ".join(f"{k} answers in {pct(sep[k])} of cases" for k in good)
                    + ("" if not weak else "; it does **not** reliably separate "
                       + ", ".join(f"{k} answers ({pct(sep[k])})" for k in weak)))
                   if good else
                   ("On the probes, the rubric does **not** reliably rank the correct answer above any bad answer type ("
                    + ", ".join(f"{k} {pct(sep[k])}" for k in weak) + ")")
                   + f". A bare correct span scores only {fmt(pm.loc['correct','rubric'])}/5 on average, so the rubric "
                   "still under-rates very short answers.")

# --- reverse-question similarity: what does it see and miss?
rs = {k: pm.loc[k, "reverse_sim"] for k in pm.index}
misses = [k for k in ("redundant", "circular", "hallucinated") if rs[k] == rs[k] and rs[k] >= rs["correct"] - 0.03]
catches = [k for k in ("off-target", "circular", "redundant") if rs[k] == rs[k] and rs[k] < rs["correct"] - 0.03]
RS_LINE = (f"Reverse-question similarity (correct {fmt(rs['correct'])}): it penalises "
           + (", ".join(f"{k} ({fmt(rs[k])})" for k in catches) if catches else "none of the bad answer types")
           + (f", but cannot see {', '.join(f'{k} ({fmt(rs[k])})' for k in misses)}, which score as high as the correct answer"
              if misses else "")
           + ". The rubric is needed for what it misses.")

# --- judge errors on the real answers
ans_ok = ans[~ans.is_impossible]
correct_real = ans_ok[ans_ok.f1 >= 0.8]
n_unfaith_correct = int((correct_real.faithfulness < 0.5).sum())
n_irrel_correct = int((correct_real.rubric_score <= 2).sum())
def _rho(a, b):
    s_ = ans[[a, b]].dropna()
    return spearmanr(s_[a], s_[b])[0] if len(s_) > 3 else float("nan")
rho_rel_f1, rho_rs_rub = _rho("answer_relevance", "f1"), _rho("reverse_sim", "rubric_score")
FAITH_FN = (f" On the real answers, {n_unfaith_correct} of {len(correct_real)} answers that match the gold (F1 ≥ 0.8) were "
            "still judged unfaithful (< 0.5): false negatives of claim verification (see 7.1)." if n_unfaith_correct else
            f" None of the {len(correct_real)} gold-matching real answers (F1 ≥ 0.8) was judged unfaithful.")
REL_FN = (f"{n_irrel_correct} of {len(correct_real)} gold-matching answers got a rubric of 2 or less: the judge sometimes "
          "reads a correct short answer as not addressing the question. These are judge errors, not relevance failures."
          if n_irrel_correct else
          f"None of the {len(correct_real)} gold-matching answers got a rubric of 2 or less.")

cmp_line = ""
if prompt_cmp is not None:
    a, b = prompt_cmp.index
    d_rec = prompt_cmp.loc[a, "flag recall"] - prompt_cmp.loc[b, "flag recall"]
    verdict = ("raised" if d_rec > 0.03 else "lowered" if d_rec < -0.03 else "barely changed")
    cmp_line = (f"* **Prompting and abstention.** Prompt {a} {verdict} flag recall: {prompt_cmp.loc[a, 'flag recall']:.2f} vs "
                f"{prompt_cmp.loc[b, 'flag recall']:.2f} with {b} (unanswerable questions answered: "
                f"{int(prompt_cmp.loc[a, 'answered unanswerable Qs'])} vs {int(prompt_cmp.loc[b, 'answered unanswerable Qs'])}). "
                f"The trade-off: abstentions on answerable questions {int(prompt_cmp.loc[a, 'abstained on answerable Qs'])} vs "
                f"{int(prompt_cmp.loc[b, 'abstained on answerable Qs'])}, and HasAns F1 {prompt_cmp.loc[a, 'HasAns F1']:.2f} vs "
                f"{prompt_cmp.loc[b, 'HasAns F1']:.2f} (partly because {a if PROMPT_VARIANT == a else b} answers in full sentences).\n")

has = df[~df.is_impossible]
B_TEXT = f"""
**Pipeline B analysis** *(generated from this run: {len(df)} questions, generator `{GEN_MODEL}`, judge `{JUDGE_MODEL}`,
prompt {PROMPT_VARIANT})*

* **Retrieval.** The gold paragraph is in the top {TOP_K_RETRIEVE} for {100*ret['Recall@3']:.0f}% of questions
  (Recall@1 = {ret['Recall@1']:.2f}). When it is missing, the right behaviour on an answerable question is to abstain.
* **Abstention.** The "Unanswerable" flag has precision {prec:.2f} and recall {rec:.2f}: the generator answered
  {n_unans_ans} of {int(df.is_impossible.sum())} unanswerable questions.
{cmp_line}* **Faithfulness.** {HALLU}
* **Is the judge trustworthy?** On {len(probes)} probe questions, faithfulness ranked the correct answer above the
  hallucinated one in {pct(chk_tbl['faithfulness: correct > hallucinated'])} of cases (means {fmt(pm.loc['correct','faithfulness'])} vs
  {fmt(pm.loc['hallucinated','faithfulness'])}). For abstentions, the judge missed an answer that *was* in the context
  {pct(ABST_MISS)} of the time, so the "abstention justified" score ({fmt(nanmean(abs_.faithfulness))}) may be optimistic by up
  to that error rate. It also called {pct(ABST_FALSE_IN)} of unanswerable questions answerable, which would wrongly mark a
  justified abstention as unfaithful.{FAITH_FN}
* **Answer Relevance.** Rubric mean {fmt(nanmean(ans.rubric_score))}/5, reverse-question similarity {fmt(nanmean(ans.reverse_sim))};
  the combined score is a relative measure, not a percentage.
  * {RUBRIC_LINE}
  * {RS_LINE}
  * The two components barely agree with each other (Spearman {fmt(rho_rs_rub)}), and combined relevance barely tracks
    correctness (Spearman with F1 {fmt(rho_rel_f1)}). {REL_FN}
* **Metric failures and biases.**
  * EM/F1 punish wording, not content: on answerable questions HasAns EM is {has.em.mean():.2f} but F1 is {has.f1.mean():.2f},
    and full-sentence answers lose EM even when correct. The judge metrics don't have this problem, but have the errors above.
  * Judge scores are sensitive to the prompt. During development the rubric marked correct short answers down for brevity
    until its prompt said a bare phrase of the right type is a complete answer; it still under-rates them somewhat.
  * {int(df.judge_failed.sum())} faithfulness verdicts could not be parsed and were left out (NaN), not scored.
  * The judge is from a different model family than the generator, which limits self-preference bias.
"""
display(Markdown(B_TEXT))
_ = (OUT_DIR / "analysis_partB.md").write_text(B_TEXT, encoding="utf-8")
''')
    nb.md("## 10. Summary")
    nb.code(r'''
summary = {"generator": GEN_MODEL, "judge": JUDGE_MODEL, "backend": LLM_BACKEND, "context_mode": CONTEXT_MODE,
           "n_questions": len(df), "retrieval": {k: round(v, 4) for k, v in ret.items()},
           "prompt_variant": PROMPT_VARIANT,
           "unanswerable_flag": {"precision": round(float(prec), 4), "recall": round(float(rec), 4)},
           "prompt_comparison": prompt_cmp.round(4).to_dict(orient="index") if prompt_cmp is not None else None,
           "judge_validation": {"n_probe_questions": len(probes), "checks": dict(zip(judge_checks.check, judge_checks.rate.round(4))),
                                "abstention_judge_miss_rate": round(float(ABST_MISS), 4),
                                "abstention_judge_false_in_context_rate": round(float(ABST_FALSE_IN), 4)},
           "final_scores": dict(zip(final.metric, final.score))}
(OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(json.dumps(summary, indent=2, default=float))
''')
    return nb


if __name__ == "__main__":
    build_part_a().save(ROOT / "PartA_Extractive_QA.ipynb")
    build_part_b().save(ROOT / "PartB_RAG_QA.ipynb")
