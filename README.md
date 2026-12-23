# OR-RLVR: SFT→RLVR for Operations Research Solver-Code Generation

Code, data, and analysis for fine-tuning a 7B language model to translate natural-language
Operations Research problems into solver code (PySCIPOpt), first by supervised fine-tuning
(SFT) and then Reinforcement Learning with Verifiable Rewards (RLVR), together with a
systematic error analysis of why RLVR's gains are bounded.

Tio Dharmawan, Irvan Zidny, Taesun Yu, Sungchul Choi.

Each stage folder (`01_…`–`09_…`) holds **both the script(s) that produced the stage and the
results they produced**; `orlib/` is the shared library those scripts call.

## Repository layout
| Path | What it is |
|---|---|
| `orlib/` | **Core library (the engine).** `data/` (dataset, filter), `reward/` (SCIP solver + graded reward), `inference/` (vLLM engine), `training/` (sft, rlvr, vLLM LoRA patch), `evaluation/` (benchmarks, evaluator), `utils/`. The stage scripts `import orlib`. |
| `config_instruct.yaml`, `requirements.txt` | Run configuration and Python dependencies. |
| `data/` | Pointer/README for the source datasets (redistributed from their original sources). |
| `00_overview/` | Dataset overview page generator. |
| `01_training_data/` | Build the training data: ground truth via SCIP (`build_ground_truth`, `extract_gt`, `finalize_ground_truth`), OR-class taxonomy (`classify_problems`, `classify_problem_class`), job-shop augmentation (`augment/`), RLVR-prompt filtering — plus the resulting class tables. |
| `02_sft/` | Supervised fine-tuning: `run_sft.py` (+ `smoke_sft.py`) and the SFT evaluation summaries. |
| `03_rlvr/` | RLVR / GRPO training: `run_rlvr.py` (+ reward-distribution and degeneracy probes) and the RLVR results. |
| `04_reward_ablation/` | Reward-design ablation: comment-stripped references, API-repair upper bound, linearity check — plus results. |
| `05_offpolicy/` | Off-policy (ORPO/OTPO) analysis: token-weight audits, in-dist vs OOD weights, likelihood displacement — plus results. |
| `06_frontier/` | Frontier / full evaluation: `vllm_full_eval.py`, `vllm_full_score.py`, `bench_compare.py`, `run_eval.py`, `score_val_fa.py` — plus frontier results. |
| `07_error_analysis/` | Error taxonomy and wrong-value symptom analysis — plus per-problem rows. |
| `08_phrasing_analysis/` | Constraint-phrasing-by-class analysis — plus results. |
| `09_data_ablation/` | Supervision-type data ablation: build arms, train arms, reasoning-data analysis — plus results. |
| `tools/` | Infrastructure helpers (vLLM/bitsandbytes isolation, broken-run recovery, timeout rescue). |

Per-stage results are the `*_fa_summary.json` (aggregate) and `*_fa_rows.jsonl` (per-problem)
files behind every number in the paper.

## Reproduce
Prerequisites: Python 3.10+, a CUDA GPU (≈24 GB for a 7B model in 4-bit + GRPO), and SCIP/PySCIPOpt.

```bash
# 1. environment
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# 2. run everything from the repo root, with the root on PYTHONPATH so `import orlib` resolves
export PYTHONPATH="$PWD"

# 3. training data (ground truth + OR-class labels)
python 01_training_data/build_ground_truth.py
python 01_training_data/classify_problems.py

# 4. SFT, then RLVR
python 02_sft/run_sft.py  --config config_instruct.yaml
python 03_rlvr/run_rlvr.py --config config_instruct.yaml

# 5. evaluation
python 06_frontier/vllm_full_eval.py
python 06_frontier/vllm_full_score.py

# 6. analyses (regenerate the tables/figures from the eval outputs)
python 07_error_analysis/ast_error_taxonomy.py
python 08_phrasing_analysis/phrasing_by_class.py
python 04_reward_ablation/analyze_linearity.py
python 09_data_ablation/reasoning_data_analysis.py
```

Each script prints or writes the summary/rows already checked in under its stage folder, so
the published results can be reproduced and compared step by step.

## Citing
If this code or these results are useful, please cite the associated paper.
