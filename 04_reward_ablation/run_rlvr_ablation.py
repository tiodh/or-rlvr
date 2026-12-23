"""
Jalankan RLVR ABLATION (R1/R2/R3) — terpisah dari run_rlvr.py (R0).
Usage: python scripts/run_rlvr_ablation.py --config config_ablation_r1.yaml
"""
import argparse
import os
import sys
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from or_rlvr.training.rlvr_ablation import run_rlvr_ablation
from or_rlvr.utils.cpu_affinity import set_cpu_affinity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_ablation_r1.yaml")
    ap.add_argument("--sft-checkpoint", default=None)
    ap.add_argument("--resume-from", default=None)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    cores = cfg.get("system", {}).get("cpu_affinity", "")
    if cores:
        set_cpu_affinity(cores)

    run_rlvr_ablation(cfg, sft_checkpoint=args.sft_checkpoint, resume_from=args.resume_from)


if __name__ == "__main__":
    main()
