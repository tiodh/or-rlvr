# Data

This directory is intentionally empty in the public release. Obtain the datasets from their
original sources and place them here.

## Training data
- **ReSocratic-29k** — public. After download, build answer keys with:
  ```
  python 01_training_data/build_ground_truth.py
  python 03_rlvr/probe_degenerate.py
  python 01_training_data/finalize_ground_truth.py   # -> data/resocratic_29k_final.json (22,290 items)
  ```
  The dataset is not modified; keys come from executing the reference code as-is under SCIP.

## Benchmarks (evaluation)
Place each as `data/benchmarks/<name>.json`:
- OptiBench, NL4OPT, MAMO-EasyLP, MAMO-ComplexLP, IndustryOR, OptMATH.

Obtain benchmark files from their respective original releases; they retain their own licenses
and are not redistributed here.
