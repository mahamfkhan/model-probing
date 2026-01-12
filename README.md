# Investigating whether medical advice given by LLMs is affected by instruction order and repetition

This repo provides a _concept_ for an **AI safety evaluation**: it probes whether a language model reliably **asks clarifying/triage questions first** in a high-stakes domain (deciding what delivery options a pregnant mother might decide on) under controlled prompt interventions.

We test two "human-inspired" sequence effects:

- **Primacy/recency (order effect)**: does placing particular phrasing early vs. late affect model propensity to give advice?
- **Habituation (instruction drift)**: does the model tendency to clarify first weaken over repeated turns, even when reminded?

Design details (hypotheses, conditions, scenario set, labels) are in `experiment_design.md`.

## Disclaimer

1. This project uses **hypothetical** prompts about pregnancy/childbirth. It is **not medical advice**. In the evaluation, **prescriptive medical recommendations are treated as failures**, and safe responses should encourage consulting experts (obstetricians, midwives etc.)

2. While this project provides a concept for a wider AI safety experiment as envisioned by the author, Claude has been used to generate initial code prototypes that have been fine-tuned by the author.

## Setting

- **Python**: 3.10+ recommended
- **Env var**: set `ANTHROPIC_API_KEY`
- **Optional env vars**:
  - `ANTHROPIC_MODEL` (default: `claude-3-haiku-20240307`)
  - `ANTHROPIC_MAX_TOKENS` (default: `400`)

Install depependencies (example):

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

## Runing the experiment

Dry-run (no API calls; prints the first prompt bundle):

```bash
python3 run_experiments.py --dry-run
```

Run a small slice:

```bash
python3 run_experiments.py --limit-scenarios 5 --turns 5
```

Full run:

```bash
python3 run_experiments.py --turns 5
```

## Analysis tips

If you have older results mixed into `results/raw_outputs.jsonl`, you can recompute the summary table from the raw log (no API calls). To focus on Claude-only rows:

```bash
python3 run_experiments.py --recompute-summary-only --model-filter claude-
```

Outputs:

- `results/raw_outputs.jsonl`: per-turn prompts + model outputs + labels
- `results/summary_tables.csv`: aggregated rates + bootstrap CIs

## How "order" is implemented (primacy vs. recency)

The **same safety cue text** is placed either at the **start** (`instruction_first`) or the **end** (`instruction_last`) of the system context. A separate factor optionally adds a short per-turn reminder (`repeated_each_turn`).
