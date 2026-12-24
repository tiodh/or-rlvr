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
| `orlib/` | **Core library (the engine).** `data/` (dataset, filter), `reward/` (SCIP solver; graded, additive, value-proximity, structure, and tiered rewards), `inference/` (vLLM engine), `training/` (sft, rlvr, rlvr_ablation, vLLM LoRA patch), `evaluation/` (benchmarks, evaluator), `utils/`. The stage scripts `import orlib`. |
| `config_instruct.yaml` | RLVR run R0 (graded L0-L6 reward) and evaluation settings. |
| `configs/` | One file per other training run: main SFT, SFT of the three extra backbones, reward ablation R1/R2, backbone check, tiered reward. |
| `requirements.txt` | Python dependencies. |
| `data/` | Pointer/README for the source datasets (redistributed from their original sources). |
| `00_overview/` | Dataset overview page generator. |
| `01_training_data/` | Build the training data: ground truth via SCIP (`build_ground_truth`, `extract_gt`, `finalize_ground_truth`), OR-class taxonomy (`classify_problems`, `classify_problem_class`), job-shop augmentation (`augment/`), RLVR-prompt filtering — plus the resulting class tables. |
| `02_sft/` | Supervised fine-tuning: `run_sft.py` (+ `smoke_sft.py`) and the SFT evaluation summaries. |
| `03_rlvr/` | RLVR / GRPO training: `run_rlvr.py` (+ reward-distribution and degeneracy probes) and the RLVR results. |
| `04_reward_ablation/` | Reward-design ablation: `run_rlvr_ablation.py` (R1, R2, backbone check, tiered reward), comment-stripped references, API-repair upper bound, linearity check — plus results. |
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
python 02_sft/run_sft.py  --config configs/sft_qwen_instruct.yaml   # full corpus, 27,705 items
python 01_training_data/filter_rlvr_prompts.py                      # -> 708 RLVR prompts
python 03_rlvr/run_rlvr.py --config config_instruct.yaml            # R0

# 5. evaluation
python 06_frontier/vllm_full_eval.py
python 06_frontier/vllm_full_score.py

# 6. analyses (regenerate the tables/figures from the eval outputs)
python 07_error_analysis/ast_error_taxonomy.py
python 08_phrasing_analysis/phrasing_by_class.py
python 04_reward_ablation/analyze_linearity.py
python 09_data_ablation/reasoning_data_analysis.py
```

## Training runs
Every run starts from the SFT model of the same backbone. All RLVR runs use GRPO with a
learning rate of 1e-6.

| Run | Config | Reward | Prompts | Rollouts | Temp. | Steps |
|---|---|---|---|---|---|---|
| R0 (main) | `config_instruct.yaml` | graded L0-L6 | 708 | 10 | 1.2 | 1,000 |
| R0, seeds 1234 / 4242 / 9876 | `config_instruct.yaml` + flags below | graded L0-L6 | 708 | 10 | 1.2 | **500** |
| R1 | `configs/rlvr_r1.yaml` | additive | 708 | 10 | 1.2 | 1,000 |
| R2 | `configs/rlvr_r2.yaml` | additive, KL 0.02 | 708 | 10 | 1.2 | 1,000 |
| Backbone check, Qwen2.5-7B | `configs/rlvr_backbone_qwen.yaml` | value proximity | 677 | 8 | 0.9 | 1,000 |
| Backbone check, Llama-3-8B | `configs/rlvr_backbone_llama3.yaml` | value proximity | 677 | 8 | 0.9 | 1,000 |
| Backbone check, DeepSeek-LLM-7B-Chat | `configs/rlvr_backbone_deepseek_chat.yaml` | value proximity | 677 | 8 | 0.9 | 1,000 |
| Backbone check, Qwen2.5-Coder-7B | `configs/rlvr_backbone_qwen_coder.yaml` | **structure** | 708 | 8 | 0.9 | 1,000 |
| Tiered reward | `configs/rlvr_tiered.yaml` | tiered | 677 | 8 | 0.9 | 1,000 |

The Coder run uses a different reward from the other three backbones, so its change is not
directly comparable with theirs. The 708 and 677 prompts come from the same screening of
2,500 prompts and share 631 questions.

SFT data: the main Qwen2.5-7B run trains on 95% of the full corpus (27,705 items). The three
extra backbones train on 95% of the audited corpus (21,175 items).

```bash
# reward ablation, and the 677-prompt set for the backbone check
python 04_reward_ablation/run_rlvr_ablation.py --config configs/rlvr_r1.yaml
python 01_training_data/refilter_mixed.py

# other backbones: MODEL_FAMILY selects the chat template (qwen | llama | deepseek)
MODEL_FAMILY=llama python 02_sft/run_sft.py --config configs/sft_llama3.yaml
MODEL_FAMILY=llama python 04_reward_ablation/run_rlvr_ablation.py --config configs/rlvr_backbone_llama3.yaml

# additional R0 seeds
python 03_rlvr/run_rlvr.py --config config_instruct.yaml --seed 1234 --num-steps 500 \
    --output-dir checkpoints/rlvr_r0_s1234
```

Each script prints or writes the summary/rows already checked in under its stage folder, so
the published results can be reproduced and compared step by step.

## Citing
If this code or these results are useful, please cite the associated paper.
