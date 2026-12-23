"""
Jalankan Stage 1 (SFT) saja.
Usage: python 02_sft/run_sft.py --config config.yaml
"""
import argparse
import yaml
from orlib.training.sft import run_sft
from orlib.utils.cpu_affinity import set_cpu_affinity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_instruct.yaml")  # Coder dibekukan 2026-07-12
    parser.add_argument("--resume-from", default=None,
                        help="Path checkpoint untuk melanjutkan training")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    cpu_cores = cfg.get("system", {}).get("cpu_affinity", "")
    if cpu_cores:
        set_cpu_affinity(cpu_cores)

    run_sft(cfg, resume_from=args.resume_from)


if __name__ == "__main__":
    main()
