# Running on the BITS CSIS Virtual Lab (primary) or Google Colab (fallback)

**Both notebooks are self-sufficient.** Upload the single `.ipynb` file and *Run All*. Nothing else is needed:
- The first cell pip-installs any missing Python packages.
- Part B **installs Ollama into `~/ollama` itself** (no root/sudo), starts the server and downloads the models.
- If Ollama can't be set up, Part B falls back to a Hugging Face model and still completes.

All results are written to an `outputs/` folder next to the notebook.

## A. BITS CSIS Virtual Lab
1. Log in to the Virtual Lab and open its Jupyter environment. 📸 *Screenshot the lab dashboard. Open a terminal and screenshot `nvidia-smi` (Part C evidence).*
2. Upload `PartA_Extractive_QA.ipynb` and `PartB_RAG_QA.ipynb`, or `git clone` the repo.
3. **Part A:** open it and click *Kernel → Restart & Run All*. It takes about 2–5 min on a GPU for 1,000 questions.
4. **Part B:** open it and click *Kernel → Restart & Run All*.
   - First run: about 1–2 min to install Ollama, plus the model downloads (llama3.1:8b ≈ 4.9 GB, qwen2.5:7b ≈ 4.7 GB).
   - Then about 20–40 min for 150 questions.
   - Every LLM call is **cached** in `outputs/partB/cache_*.jsonl`. If the session dies, *Run All* again and it resumes.
   - GPU with less than 12 GB? Add a cell at the very top before running:
     `import os; os.environ["GEN_MODEL"]="llama3.2:3b"; os.environ["JUDGE_MODEL"]="qwen2.5:3b"`
5. Download both notebooks **with outputs** (*File → Download*) into `outputs/final/` of the repo, and export HTML copies:
   `jupyter nbconvert --to html outputs/final/*.ipynb`

## B. Google Colab (if the lab doesn't work)
1. Open colab.research.google.com, then *File → Upload notebook*.
2. Choose *Runtime → Change runtime type → T4 GPU*.
3. *Runtime → Run all*. That's it for both parts. On a T4 (15 GB), Ollama runs the 8B and 7B models one at a time and swaps them automatically.
4. Download the executed notebook (*File → Download → .ipynb*). Colab deletes `outputs/` when the session ends, so download
   `outputs/` from the file panel first if you want the CSVs and plots.

## Config knobs (set with `os.environ[...]` in a cell at the very top)
| Variable | Default | Meaning |
|---|---|---|
| `N_QUESTIONS_A` | 1000 | Part A sample size (balanced). Use 11873 for the full validation split. |
| `N_QUESTIONS_B` | 150 | Part B sample size (balanced) |
| `LLM_BACKEND` | ollama | `ollama` or `hf` |
| `GEN_MODEL` / `JUDGE_MODEL` | llama3.1:8b / qwen2.5:7b | Ollama tags (or HF ids with `hf`) |
| `CONTEXT_MODE` | retrieved | `gold` = oracle-passage ablation |
| `PROMPT_VARIANT` | v2 | Generator prompt: `v2` few-shot, checks every detail (better abstention); `v1` original zero-shot |
| `COMPARE_PROMPTS` | 1 | Also run the other prompt once and print a v1-vs-v2 abstention table (`0` to skip) |
| `N_JUDGE_PROBES` | 20 | Questions used to validate the judge (5 hand-made answers each) |
| `OLLAMA_HOST` | http://localhost:11434 | Any spelling works (`0.0.0.0:11434`, `localhost`); the scheme is added if missing |
| `PROJECT_DIR` | cwd | Where `outputs/` is written |

## Screenshot checklist (Part C)
- [ ] `screenshots/virtual_lab/`: lab login/dashboard, `nvidia-smi`, the notebooks running on the lab host (the setup cell prints the GPU and host name)
- [ ] `screenshots/partA/`: section 3.1 Top-K test cases, the metrics table, the Recall@K plot, the low-R@1/high-MRR table
- [ ] `screenshots/partB/`: the section 2 Ollama install and model list, the 5.1 execution log (context, response, Unanswerable flag), the 5.3 prompt comparison, the 6.1 judge validation tables, the 7 final scores
- [ ] Analysis text: both notebooks now **write the analysis from the run's numbers** (Part A: Critical Analysis 1 and 2; Part B: section 9), and save it as `.md` files in `outputs/`. Read it against the tables, edit if needed, and paste it into the report.
- [ ] Human evaluation (Part B section 8): fill `outputs/partB/human_eval.csv` and re-run that cell. The brief's objective asks for this.

## Troubleshooting
| Symptom | Fix |
|---|---|
| "Falling back to the Hugging Face transformers backend" | Ollama couldn't download or start. Check `outputs/partB/ollama_serve.log` and internet access. The run still works with the HF model. |
| Ollama very slow, or CUDA OOM | Use the 3B pair (`llama3.2:3b` / `qwen2.5:3b`), see step A4 |
| `datasets` can't reach the Hub | Set `HF_ENDPOINT` if the lab has a mirror, or run on Colab |
| Judge returns broken JSON | Already handled: JSON mode plus a lenient parser, and a missing verdict counts as *unsupported* |
| Want to pre-install Ollama from a terminal | `bash scripts/setup_ollama.sh` (optional, same code as the notebook) |
