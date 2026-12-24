"""
Jalankan Stage 2 (RLVR / P-GRPO) saja.
Usage: python 03_rlvr/run_rlvr.py --config config.yaml \
           --sft-checkpoint ./checkpoints/sft/final
"""
import argparse
import yaml
from orlib.training.rlvr import run_rlvr
from orlib.utils.cpu_affinity import set_cpu_affinity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_instruct.yaml")  # Coder dibekukan 2026-07-12
    parser.add_argument("--sft-checkpoint", default=None,
                        help="Override path adapter SFT (default dari config)")
    parser.add_argument("--resume-from", default=None,
                        help="Path checkpoint RLVR untuk melanjutkan training")
    parser.add_argument("--seed", type=int, default=None,
                        help="Override rlvr.seed (default 42)")
    parser.add_argument("--num-steps", type=int, default=None,
                        help="Override rlvr.num_steps")
    parser.add_argument("--output-dir", default=None,
                        help="Override rlvr.output_dir")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.seed is not None:
        cfg["rlvr"]["seed"] = args.seed
    if args.num_steps is not None:
        cfg["rlvr"]["num_steps"] = args.num_steps
    if args.output_dir is not None:
        cfg["rlvr"]["output_dir"] = args.output_dir

    cpu_cores = cfg.get("system", {}).get("cpu_affinity", "")
    if cpu_cores:
        set_cpu_affinity(cpu_cores)

    run_rlvr(cfg, sft_checkpoint=args.sft_checkpoint, resume_from=args.resume_from)


if __name__ == "__main__":
    main()
