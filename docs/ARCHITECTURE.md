# Architecture

## Top-level layout

```
no-recipe/
├── benchmark_runner/        # Core CLI + library (no paper experiments here)
│   ├── cli.py                  # `benchmark-runner` Click entrypoint
│   ├── config.py               # Pydantic BenchmarkConfig
│   ├── pipeline.py             # End-to-end fine-tune + eval orchestration
│   ├── model_names.py          # Cross-backend model-name resolution
│   ├── data/                   # `shuffle.py` deterministic real-train shuffle
│   ├── backends/               # Pluggable training backends
│   │   ├── base.py                # TrainingBackend protocol
│   │   ├── local.py               # HuggingFace + PEFT LoRA on caller's GPU
│   │   └── private_http.py        # Generic OpenAI-compat HTTP backend
│   ├── inference/              # Direct OpenAI-compat inference for `--mock`
│   ├── eval/                   # Metric computation, evaluators, plugins
│   ├── io/                     # JSONL/Parquet loaders + caching
│   ├── presets/                # 11 benchmark definitions + converters
│   └── report/                 # HTML report generator
│
├── experiments/             # Per-paper-section runners (paper §4 + appendices)
│   ├── generate.py             # Shared async generation engine (1.8K LOC)
│   ├── conditioning/           # §4.1 — zero_shot.py / few_shot.py / retrieval.py
│   │   ├── zero_shot.py           # Static, Spec-driven, Persona, Taxonomy
│   │   ├── few_shot.py            # Random, Taxonomical, Embedding, Difficulty,
│   │   │                          #   IFD, Uncertainty, Adversarial
│   │   ├── retrieval.py           # Random/Semantic Wikipedia, Semantic HF
│   │   ├── prompting.py           # Attribute slots, taxonomy templates
│   │   ├── samplers.py            # Few-shot seed selectors
│   │   ├── _wikipedia_context.py  # HF Wikipedia paragraph stream
│   │   ├── _cohere_context.py     # Cohere semantic search over Wikipedia
│   │   └── print_results.py
│   ├── data_processing/        # §4.2 — diversity / quality / importance
│   │   ├── filters.py             # 13 BaseFilter subclasses
│   │   ├── pipeline.py            # generate_filtered_dataset loop
│   │   ├── run_individual.py      # Runner for tab:filter-individual
│   │   └── print_results.py
│   ├── orchestration/          # §4.3 — pipeline replication
│   │   ├── pipeline_comparison.py # Self-Instruct, AttrPrompt, Evol-Instruct,
│   │   │                          #   Arena Learning, AgentInstruct (+ helpers
│   │   │                          #   for AugGPT, Magpie, Scaffold, EntiGraph,
│   │   │                          #   Agent-FLAN, PersonaHub via generate.py)
│   │   └── README.md
│   ├── intrinsic/              # §4.4 + Appendix H
│   │   └── intrinsic_analysis.py
│   ├── training_objectives/    # Appendix D — `decoder-objectives-pilot` CLI
│   │   ├── cli.py, config.py, pipeline.py, runners.py, teacher.py
│   └── baselines/              # Student / Teacher rows in every paper table
│       ├── student.py
│       └── teacher.py
│
├── scripts/                 # Post-hoc analysis (Appendices H, I, J)
│   ├── compute_d3_all.py           # 51-feature D3 bank (App. H)
│   ├── compute_diagnostic_signature.py  # tab:intrinsic-extrinsic-corr
│   ├── loo_score_metrics.py        # tab:loo-predictive
│   ├── analyze_d3_correlations.py
│   ├── recompute_diversity_squad_cuad.py  # tab:span-validity-summary (App. I)
│   ├── error_analysis.py           # tab:agreement-map + tab:sensitivity-predictors (App. J)
│   ├── ci_extract.py
│   └── export_paper_tables.py      # Aggregates artifacts → LaTeX
│
├── examples/                # Tiny mock JSONL for smoke tests
├── tests/                   # Unit + integration tests
└── docs/                    # METHODS / BENCHMARKS / ARCHITECTURE (this file)
```

The split rule: anything under `experiments/<section>/` produces synthetic
training data and/or a fine-tuned model + eval row for that paper section.
Anything under `scripts/` is post-hoc analysis on the artifacts those
runners emit.

## End-to-end pipeline

`benchmark_runner.pipeline.BenchmarkPipeline` orchestrates one paper
table cell:

1. **Load test data** from a preset or external JSONL.
2. **Sample eval subset** (stratified by category, fixed seed).
3. **Per training set, fine-tune** via the configured backend. Results
   are cached so re-runs skip completed fine-tunes.
4. **Run inference** on the eval subset (concurrent, retry-with-backoff).
5. **Compute metrics** via `benchmark_runner/eval/`. Bootstrap CIs
   (1,000 resamples) are always computed unless explicitly disabled.
6. **Render report** to `report.html` and `summary.json`.

For paper sweeps, an outer driver in `experiments/<section>/` invokes
the pipeline once per (method, benchmark) cell and aggregates results.

## Backends

A backend is anything implementing the `TrainingBackend` protocol in
`benchmark_runner/backends/base.py`:

```python
class TrainingBackend(Protocol):
    async def train(...) -> TrainResult: ...
    async def infer(...) -> list[str]: ...
    async def evaluate(...) -> dict[str, MetricResult]: ...
```

The default implementation uses HuggingFace `AutoModelForCausalLM` +
PEFT LoRA + TRL `SFTTrainer` on the caller's GPU. The LoRA adapter is
saved to `artifacts/local_train/<name>_<ts>_<uid>/adapter/`;
`evaluate()` reloads it via `PeftModel.from_pretrained` and runs greedy
`model.generate()`. An alternate `private_http.py` implementation exists
for users who want to delegate training to a self-hosted OpenAI-compatible
server; both share the chat-template logic in
`benchmark_runner/tinker/prompt_format.py` so the data the model sees is
byte-identical regardless of choice.

## Generation engine

Every paper-section runner imports from `experiments/generate.py`, which
exposes:

- `BENCHMARKS`, `BENCHMARK_LIST` — the 11 benchmarks and their specs
- `GenConfig`, `resolve_model`, `make_client` — provider/model resolution
- `build_user_prompt`, `format_demo`, `format_row` — prompt templates
- `load_example_pool`, `load_labels` — real-data loaders
- `generate_dataset` — async loop with retries, dedup, format validation
- `generate_dataset_paraphrase` — for AugGPT, Magpie patterns
- `generate_dataset_evol_instruct` — for Evol-Instruct
- `generate_dataset_agentinstruct` — for AgentInstruct

A runner builds a per-call `prompt_fn` and a `method_tag`, then awaits
`generate_dataset(...)`. Output goes to
`data/generated/<bench>_<method_tag>_<model>_n<size>.jsonl`.

## Evaluation

`benchmark_runner/eval/`:

- `metrics.py`: generic metrics (exact match, JSON validity, regex
  format adherence, length stats).
- `benchmark_metrics.py`: benchmark-specific metrics (CoNLL span F1,
  Spider exec accuracy, BFCL AST match, ROUGE-L, GSM8K numeric exact
  match, etc.).
- `evaluator.py`: orchestrates per-row evaluation + bootstrap.
- `evaluators/`: pluggable task-specific evaluators (NER, BFCL, code
  execution, JSON schema).
- `d3_metrics.py`: the intrinsic-metric bank used in §4.4.

## Caching

Two caches:

- **Preset cache**: `~/.cache/benchmark-runner/presets/<name>/` — HF
  dataset downloads, normalized JSONL, label sets.
- **Run cache**: per-run `cache/` subdirectory inside the artifacts
  directory — fine-tune job IDs, model IDs, eval predictions. Re-runs
  skip completed steps, making the full sweep idempotent.
