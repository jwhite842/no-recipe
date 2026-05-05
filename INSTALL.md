# Installation

## Prerequisites

- Python ≥ 3.10
- `pip` ≥ 23.0
- ~30 GB free disk space for cached benchmark splits and intermediate
  artifacts.
- A CUDA GPU is required for any actual fine-tuning (Appendix D training
  objectives need ≥ 24 GB; LoRA fine-tunes elsewhere fit on a single 24 GB
  GPU). All experiments can be exercised end-to-end on CPU using
  `--mock`.

## 1. Clone & install the package

```bash
git clone https://github.com/anonymous/no-recipe.git
cd no-recipe
python -m venv .venv && source .venv/bin/activate
pip install -e ".[train]"
```

To install dev tools (pytest, etc.) as well:

```bash
pip install -e ".[train,dev]"
```

## 2. API keys

Copy `.env.example` to `.env` and fill in only the keys the experiments
you plan to run actually need.

| Variable               | Used by                                                   |
| ---------------------- | --------------------------------------------------------- |
| `HF_TOKEN`             | Gated Llama-family tokenizers and weights                 |
| `OPENAI_API_KEY`       | `text-embedding-3-small` features (intrinsic metrics);    |
|                        | LLM-as-judge filter (set `--llm-judge openai`)            |
| `ANTHROPIC_API_KEY`    | Optional alternate judge for §4.2                         |
| `COHERE_API_KEY`       | Optional, only for the `semantic_wikipedia` retrieval     |
|                        | variant in Appendix F                                     |

```bash
cp .env.example .env
# edit .env in your editor of choice
```

## 3. Download the 11 benchmark presets

```bash
benchmark-runner prepare --all
```

This downloads CoNLL-2003, MNLI, CLINC150, Banking77, SQuAD v2, CUAD,
GSM8K, Spider, SAMSum, BFCL, HellaSwag, and XSum from HuggingFace and
caches them under `~/.cache/benchmark-runner/presets/<name>/`. Run-time
≈ 10–15 minutes on a typical home connection.

## 4. Smoke test

```bash
benchmark-runner run \
  --test ./examples/test.jsonl \
  --train toolA=./examples/train_toolA.jsonl \
  --train toolB=./examples/train_toolB.jsonl \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --mock
```

If this finishes in < 30 seconds and writes `report.html` and
`summary.json` under `./artifacts/`, the install is good.

## Troubleshooting

- **HuggingFace download stalls on `bigbio/cuad-qa`** — the CUAD preset
  fetches the JSON via direct HTTP if HF Hub is rate-limited. If both
  fail, set `--max-eval 100` and re-run; the preset will fall back to the
  cached manifest.
- **`bitsandbytes` install fails on macOS** — it's only required by the
  `train` extra; you can omit `[train]` for everything except Appendix D.
- **`HF_TOKEN` not set when loading Llama tokenizer** — the Llama family
  is gated; request access on Hugging Face and export `HF_TOKEN`.
