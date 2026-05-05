# Benchmarks

The 11 benchmarks evaluated in the paper, their licenses, and the
HuggingFace dataset IDs we resolve to. Run `benchmark-runner prepare
--all` to download all of them.

| Paper name  | HF dataset                  | Task                | Domain        | Metric        | Train | Eval  | Licence                |
| ----------- | --------------------------- | ------------------- | ------------- | ------------- | ----- | ----- | ---------------------- |
| Banking77   | `PolyAI/banking77`          | Intent classif.     | Finance       | Accuracy      | 10003 | 1000  | CC BY 4.0              |
| CLINC150    | `clinc/clinc_oos` (`plus`)  | Intent classif.     | Dialogue      | Accuracy      | 15000 | 1000  | CC BY 3.0              |
| CoNLL-2003  | `eriktks/conll2003`         | NER                 | News wire     | Span F1       | 14041 | 1000  | DUA (Reuters)          |
| MNLI        | `glue` (`mnli`)             | NLI                 | Multi-genre   | Accuracy      | 15000 | 1000  | OANC (varies)          |
| SQuAD v2    | `squad_v2`                  | Extractive QA       | Wikipedia     | F1 / EM       | 15000 | 1000  | CC BY-SA 4.0           |
| BFCL        | (custom loader)             | Function calling    | API / tools   | AST match     | 1000  | 1000  | Apache 2.0             |
| HellaSwag   | `Rowan/hellaswag`           | Commonsense         | Everyday      | Accuracy      | n/a   | 1000  | MIT                    |
| XSum        | `EdinburghNLP/xsum`         | Summarization       | BBC news      | ROUGE-L       | 15000 | 1000  | © BBC, research only   |
| CUAD        | `theatticusproject/cuad-qa` | Contract extraction | Legal         | F1 / EM       | 15000 | 1000  | CC BY 4.0              |
| Spider      | `xlangai/spider`            | Text-to-SQL         | Database      | Exec. acc.    | 7000  | 1000  | CC BY-SA 4.0           |
| GSM8K       | `openai/gsm8k` (`main`)     | Math reasoning      | Grade school  | Exact match   | 7473  | 1000  | MIT                    |

All numerical totals reflect the **15K cap** for LoRA fine-tuning on 8B
models and the **1,000-sample** evaluation subset (or the full eval
split if smaller). Sampling is stratified by category/label where
metadata permits and uses `seed=42`.

## Preset definitions

Every benchmark is represented as a `BenchmarkPreset` in
`benchmark_runner/presets/registry.py` with these fields:

- `hf_dataset` / `hf_config` / `hf_revision` (pinned dataset commit)
- `hf_train_split`, `hf_test_split`
- `task_type`: one of `classification`, `ner`, `extractive_qa`, `nli`,
  `summarization`, `function_calling`, `multiple_choice`,
  `text_to_sql`, `math_reasoning`, `contract_extraction`,
  `commonsense_reasoning`
- `system_prompt`: canonical prompt prepended/replaced on every
  training row (see `get_canonical_system_prompt()`)
- `labels`: closed-set label list for classification benchmarks
- `metric`: scoring fn name resolved by `eval/benchmark_metrics.py`

To add a benchmark, append a new preset dict to `PRESET_BENCHMARKS` and
implement a converter in `benchmark_runner/presets/converters.py`.

## Pinned revisions

We pin every HuggingFace dataset to a specific Git revision so that
re-runs months later see byte-identical inputs. The revisions live in
`hf_revision` fields in `benchmark_runner/presets/registry.py`. If a
revision becomes unavailable, the loader falls back to the head of the
default branch and emits a warning.
