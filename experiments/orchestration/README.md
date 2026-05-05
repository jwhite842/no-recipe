# §5.3 — Pipeline orchestration replication

Self-contained runner that replicates every published pipeline appearing
in Table `tab:full-pipelines`: AugGPT, AttrPrompt, PersonaHub,
Self-Instruct, Evol-Instruct, Magpie, Arena Learning, EntiGraph,
Agent-FLAN, AgentInstruct (plus a Scaffold baseline).

## Usage

```bash
# All benchmarks × all methods (n=1000 per cell)
python experiments/orchestration/pipeline_comparison.py --size 1000

# Single benchmark, single method
python experiments/orchestration/pipeline_comparison.py \
    --size 1000 --benchmarks gsm8k --methods evol_instruct

# Skip training (only generate + evaluate)
python experiments/orchestration/pipeline_comparison.py \
    --size 1000 --skip-train
```

Outputs to `artifacts/pipeline_comparison/<benchmark>/run_*/` with
`summary.json` containing per-method scores and bootstrap CIs.
