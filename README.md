# no-recipe

Reproducibility code for the paper:

> **There Is No Universal Recipe: A Controlled Study of Synthetic Data
> Generation Pipelines.** Anonymous authors. NeurIPS 2026 (Datasets and
> Benchmarks Track), under review.

This repository contains the controlled evaluation harness, the
experiment runners for every paper §4 subsection, and the configurations
needed to reproduce every table and figure.

## What's here

| Path                                     | Paper section                                                  |
| ---------------------------------------- | -------------------------------------------------------------- |
| `experiments/conditioning/`              | §4.1 — zero-shot, few-shot, retrieval-augmented conditioning   |
| `experiments/data_processing/`           | §4.2 — diversity / quality / importance filters                |
| `experiments/orchestration/`             | §4.3 — end-to-end pipeline replication                         |
| `experiments/intrinsic/`                 | §4.4 + Appendix H — intrinsic metric analysis                  |
| `experiments/training_objectives/`       | Appendix D — training-objectives study (cKD, GKD, DPO, ...)    |
| `experiments/baselines/`                 | Student / Teacher rows in every results table                  |
| `experiments/generate.py`                | shared async generation engine used by every experiment        |
| `benchmark_runner/`                      | CLI + library: training, inference, eval, reporting            |
| `benchmark_runner/presets/`              | The 11 benchmarks (Banking77, CLINC150, CoNLL-2003, MNLI, …)   |
| `scripts/`                               | Paper-table / figure / metric utilities (Appendix H, I, J)     |
| `examples/`                              | Tiny mock data for smoke tests                                 |
| `docs/METHODS.md`                        | Full paper-row ↔ code-path mapping                             |

See `docs/METHODS.md` for the paper-row ↔ code-path map and `REPRODUCE.md`
for the commands that produced every table.

## Quick install

```bash
git clone https://github.com/anonymous/no-recipe.git
cd no-recipe
python -m venv .venv && source .venv/bin/activate
pip install -e ".[train]"
```

See `INSTALL.md` for full setup (API keys, dataset preparation, GPU
requirements).

## Quick smoke test (no API keys)

```bash
benchmark-runner run \
  --test ./examples/test.jsonl \
  --train toolA=./examples/train_toolA.jsonl \
  --train toolB=./examples/train_toolB.jsonl \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --mock
```

This exercises the full pipeline (data load → mock fine-tune → eval →
report) against tiny mock datasets in seconds.

## Reproducing a single section

```bash
# §4.1 conditioning (zero-shot + few-shot + retrieval)
python experiments/conditioning/zero_shot.py
python experiments/conditioning/few_shot.py
python experiments/conditioning/retrieval.py

# §4.2 filtering
python experiments/data_processing/run_individual.py

# §4.3 orchestration
python experiments/orchestration/pipeline_comparison.py --size 1000

# §4.4 + Appendix H — intrinsic metrics
python experiments/intrinsic/intrinsic_analysis.py

# Appendix D — training objectives
decoder-objectives-pilot --benchmark gsm8k --objective ckd
```

`REPRODUCE.md` maps every paper table/figure to the script and config
that produced it.

## Datasets

The 11 benchmarks are pulled from HuggingFace Hub via
`benchmark-runner prepare --all` (caches under
`~/.cache/benchmark-runner/presets/<name>/`). The synthetic datasets we
generated for every method × benchmark cell are released under a separate
HuggingFace repository — see `CROISSANT.md` for the metadata file and
hosting details.

## Code & data licence

MIT License — see `LICENSE`. The 11 benchmarks retain their upstream
licences, summarised in `docs/BENCHMARKS.md`.
