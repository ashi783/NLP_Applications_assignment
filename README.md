# NLP Applications, Assignment 1 (PS21): Extractive vs Generative QA on SQuAD v2.0

We build two question-answering systems on **SQuAD v2.0** and evaluate them. The full brief is in
[`docs/Assignment-1-PS21.pdf`](docs/Assignment-1-PS21.pdf). The work plan and status are in [`PLAN.md`](PLAN.md).

| Notebook | Covers | Marks |
|---|---|---|
| [`PartA_Extractive_QA.ipynb`](PartA_Extractive_QA.ipynb) | Pipeline A (RoBERTa extractive QA, Top-K with confidence scores and a no-answer flag), plus Recall@K, MRR and MAP written from scratch, the Recall@K plot and both critical analyses | 3 + 2 |
| [`PartB_RAG_QA.ipynb`](PartB_RAG_QA.ipynb) | Pipeline B (dense retrieval, then Llama-3.1-8B through Ollama with an "Unanswerable" contract), plus LLM-as-a-Judge Faithfulness and Answer Relevance | 3 + 2 |

Both notebooks are **self-sufficient**: upload just the `.ipynb` file to the BITS Virtual Lab or Colab and *Run All*.
Part B installs Ollama (no root needed) and downloads its models by itself.
How to run them: **[`RUN_ON_LAB.md`](RUN_ON_LAB.md)**.

## Repository layout
```
NLP_QA_Assignment/
├── PartA_Extractive_QA.ipynb    # DELIVERABLE (generated, see below)
├── PartB_RAG_QA.ipynb           # DELIVERABLE (generated)
├── src/qa/                      # the real code: one module per concern
│   ├── text_norm.py             #   SQuAD normalisation, EM, F1
│   ├── rank_metrics.py          #   Recall@K, RR, AP, MRR, MAP (from scratch)
│   ├── analysis.py              #   diminishing returns, calibration / ECE
│   ├── data.py                  #   SQuAD v2 loading, balanced sampling
│   ├── extractive.py            #   Pipeline A
│   ├── retrieval.py             #   dense retriever (MiniLM + cosine)
│   ├── llm.py                   #   Ollama / HF client with a response cache
│   ├── rag.py                   #   Pipeline B prompt and Unanswerable parsing
│   └── judge.py                 #   Faithfulness and Answer Relevance judges
├── scripts/
│   ├── build_notebooks.py       # src/qa + cell text -> the two .ipynb files
│   └── setup_ollama.sh          # optional: pre-install Ollama from a terminal
├── tests/test_metrics.py        # hand-checked unit tests for the metrics
├── outputs/                     # run artefacts (git-ignored; keep final ones in outputs/final/)
├── screenshots/                 # Part C evidence: partA/, partB/, virtual_lab/
└── docs/Assignment-1-PS21.pdf
```

## Working on it as a team
```powershell
git clone <repo-url>
cd NLP_QA_Assignment
python -m venv .venv
.venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build
pip install -r requirements.txt
python -m pytest -q             # metric unit tests
python scripts/build_notebooks.py
```
**Rule:** change the code in `src/qa/*.py` or the cell text in `scripts/build_notebooks.py`, then rebuild.
Don't hand-edit the generated `.ipynb` files, because the next rebuild overwrites them. Commit the rebuilt notebooks without outputs.
The executed copies with outputs from the lab are the submission. Keep them in `outputs/final/`.
