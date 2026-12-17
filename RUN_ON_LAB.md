# Running on the BITS CSIS Virtual Lab (primary) or Google Colab (fallback)

Part A needs only a GPU (or CPU) and internet access for Hugging Face downloads.
Part B also needs an **Ollama** server. The notebook starts it for you if it's installed.

## A. BITS CSIS Virtual Lab
1. Log in to the Virtual Lab and open a **terminal** in the Jupyter environment. 📸 *Screenshot the lab dashboard, and `nvidia-smi` in the terminal (Part C evidence).*
2. Get the project:
   ```bash
   git clone <repo-url> && cd NLP_QA_Assignment        # or upload and unzip nlp_qa.zip
   ```
3. **Part A:** open `PartA_Extractive_QA.ipynb`, then *Kernel → Restart & Run All*. It takes about 2–5 min on a GPU for 1,000 questions.
   The first cell installs any missing pip packages.
4. **Part B:** install Ollama and pull the two models once. No root is needed:
   ```bash
   bash scripts/setup_ollama.sh
   ```
   This downloads about 4.9 GB (llama3.1:8b) + 4.7 GB (qwen2.5:7b). With less than 12 GB of GPU memory, use the small pair instead:
   `GEN_MODEL=llama3.2:3b JUDGE_MODEL=qwen2.5:3b bash scripts/setup_ollama.sh`, and set the same two env vars
   in the notebook config cell (`os.environ["GEN_MODEL"]=...`) before running it.
5. Open `PartB_RAG_QA.ipynb` and *Run All*. Expect about 20–40 min for 150 questions. The generator and judge calls are
   **cached** in `outputs/partB/cache_*.jsonl`, so if the session dies, re-run and it resumes where it stopped.
6. Save both notebooks **with outputs** into `outputs/final/`, and export HTML copies:
   `jupyter nbconvert --to html outputs/final/*.ipynb`

## B. Google Colab (if the lab doesn't work)
Set *Runtime → Change runtime type → T4 GPU*, then run this in the first cell:
```python
!git clone <repo-url> /content/NLP_QA_Assignment     # or upload nlp_qa.zip and unzip
%cd /content/NLP_QA_Assignment
import os; os.environ["PROJECT_DIR"] = "/content/NLP_QA_Assignment"
```
* **Part A:** open the notebook from the repo (File → Open → Upload or GitHub) and *Run all*.
* **Part B:** a T4 has 15 GB, so the 8B and 7B models in Q4 fit one at a time, and Ollama swaps them automatically. Run
  `!bash scripts/setup_ollama.sh` once in a cell, then *Run all*. Colab can't run `ollama serve` in the foreground,
  but the script and notebook both start it in the background.
* No Ollama at all? Set `os.environ["LLM_BACKEND"] = "hf"` before the config cell. It then runs
  `Qwen/Qwen2.5-3B-Instruct` through transformers (slower, same metrics).

## Config knobs (environment variables, set before the config cell)
| Variable | Default | Meaning |
|---|---|---|
| `N_QUESTIONS_A` | 1000 | Part A sample size (balanced). Use 11873 for the full validation split. |
| `N_QUESTIONS_B` | 150 | Part B sample size (balanced) |
| `LLM_BACKEND` | ollama | `ollama` or `hf` |
| `GEN_MODEL` / `JUDGE_MODEL` | llama3.1:8b / qwen2.5:7b | Ollama tags (or HF ids with `hf`) |
| `CONTEXT_MODE` | retrieved | `gold` = oracle-passage ablation |
| `PROJECT_DIR` | cwd | Where `outputs/` is written |

## Screenshot checklist (Part C)
- [ ] `screenshots/virtual_lab/`: lab login/dashboard, `nvidia-smi`, `ollama list`, the notebook running on the lab host
- [ ] `screenshots/partA/`: section 3.1 Top-K test cases, the metrics table, the Recall@K plot, the low-R@1/high-MRR table
- [ ] `screenshots/partB/`: section 2 model list, the 5.1 execution log (context, response, Unanswerable flag), the 6.1 judge sanity check, the 7 final scores

## Troubleshooting
| Symptom | Fix |
|---|---|
| `Ollama is not installed` | Run `bash scripts/setup_ollama.sh`, or use `LLM_BACKEND=hf` |
| Ollama very slow, or CUDA OOM | Use the 3B pair (`llama3.2:3b` / `qwen2.5:3b`) |
| `datasets` can't reach the Hub | Set `HF_ENDPOINT` if the lab has a mirror, or download `squad_v2` once on Colab and copy the cache |
| Judge returns broken JSON | Already handled: JSON mode plus a lenient parser, and a missing verdict counts as *unsupported* |
