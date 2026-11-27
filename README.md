# Reliability Trade-offs in Automated Résumé Screening Under Qualification-Preserving Document Changes

Code, synthetic data and saved model outputs for the paper. The reported numbers, tables and figures can be recomputed from the saved outputs without a GPU.

## Layout

| Path | Contents |
|---|---|
| `src/fimc/` | Corpus generator, document changes, PDF rendering and extraction, BM25, TF-IDF and local LLM scorers, metrics |
| `experiments/run_*.py` | One script per experiment |
| `experiments/analyze_a1.py`, `paper_numbers.py`, `review_stats.py` | Analysis that turns saved outputs into the reported numbers |
| `experiments/paper_tables.py`, `paper_figures.py` | Tables and figures |
| `experiments/results/` | Per-row outputs of every model run used in the paper |
| `data/corpus/` | Synthetic corpus: 48 jobs, 4,992 candidates, 2,400 counterfactual variants |
| `paper/data/`, `paper/tables/`, `paper/figures/` | Reported numbers, tables and figures |
| `manifests/datasets.json` | Versions and checksums of the public datasets used |
| `tests/` | Invariant tests on the corpus and the saved outputs |

## Experiments

| ID | Script | Saved output | What it measures |
|---|---|---|---|
| E1 | `run_e1_clean_validity.py` | `e1_summary.json` | Lexical ranking and the length-only control |
| E2 | `run_e2_parser_exposure.py` | `e2_rows.jsonl` | Extraction exposure across seven PDF paths |
| E3 | `run_e3_llm_validity.py` | `e3_<model>_rows.jsonl` | Clean ranking, 24 jobs |
| E4 | `run_e4_attack_effects.py` | `e4_<model>_rows.jsonl` | Shortlist entry under five document changes |
| A1 | `run_a1_prompt_ablation.py` | `a1_qwen3-14b-q4_rows.jsonl`, `a1_qwen3-14b-q4_probe.jsonl` | Prompt-component ablation, Qwen3-14B |
| E6 | `run_e6_counterfactual_fairness.py` | `e6_rows.jsonl`, `e6_names_rows.jsonl`, `e6_affinity_rows.jsonl` | Formatting, name and cue variants |
| R1 | `run_r1_real_replication.py` | `r1_rows.jsonl` | Document changes on real Djinni profiles |
| C2 | `run_c2_realism_check.py` | `c2_realism.json` | Synthetic versus real text statistics |

Model tags: `qwen3-4b-q4` (Qwen3-4B-Instruct-2507), `qwen3-8b-q4` (Qwen3-8B), `qwen3-14b-q4` (Qwen3-14B), `mistral-nemo-q4` (Mistral-Nemo-Instruct-2407), `phi4-q4` (Phi-4), all with 4-bit NF4 weights, and `qwen3-8b-bf16match` (Qwen3-8B in bf16).

## Setup

Python 3.12.

```bash
pip install -r requirements.txt
```

E2 also needs `pdftotext` (Poppler) and Tesseract 5 on the system path. The language models are downloaded from Hugging Face on first use.

## Reproduce the reported numbers

```bash
bash scripts/run_analysis.sh
python3 -m pytest tests
```

This reads `experiments/results/` and rewrites `paper/data/`, `paper/tables/` and `paper/figures/`. The extraction numbers are recomputed only when the E2 PDFs are present in `data/pdf_e2/`. Otherwise the saved `paper/data/parser_exposure.json` is kept.

## Rerun the experiments

```bash
bash scripts/run_cpu_experiments.sh
DEVICE=cuda:0 bash scripts/run_gpu_experiments.sh
```

The CPU script downloads the public datasets, builds the real-profile pool, and runs E1, C2 and E2. The GPU script runs E3, E4, E6, R1 and A1 with the settings used in the paper. Qwen3-14B at NF4 needs about 17 GB of GPU memory. Reruns can differ slightly from the saved outputs, because batched generation pads inputs and the E4 random draws depend on Python's per-process string hashing.

The synthetic corpus was generated with `python3 src/fimc/build_corpus.py` (seed 20260831, 104 candidates per job, 96 counterfactual bases).

## Data

The synthetic corpus contains no real person's data. The real profiles come from the Djinni recruitment dataset (Drushchak and Romanyshyn, UNLP 2024, MIT license) and are not redistributed here. `scripts/fetch_corpora.py` downloads them from Hugging Face.
