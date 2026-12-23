"""
Jalankan evaluasi pada satu checkpoint saja.
Usage: python 06_frontier/run_eval.py --checkpoint ./checkpoints/sft/final
"""
import argparse
import os
import yaml
from orlib.evaluation.evaluator import Evaluator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_instruct.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--backend", choices=["hf", "vllm"], default=None,
                        help="override evaluation.backend di config")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    # backend 'vllm' menjalankan generasi di subprocess (.venv-vllm) -> butuh path config
    cfg["_config_path"] = os.path.abspath(args.config)
    if args.backend:
        cfg["evaluation"]["backend"] = args.backend

    evaluator = Evaluator(cfg)
    evaluator.evaluate_checkpoint(args.checkpoint)
    evaluator.print_summary()


if __name__ == "__main__":
    main()
