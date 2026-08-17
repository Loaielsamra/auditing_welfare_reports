# Welfare-signal robustness audit

A robustness audit for model self-reports of subjective experience and wellbeing, built for the Apart Research Digital Minds Research Sprint (August 2026).

A self-report is only welfare evidence if it reflects an internal state rather than the way the question was asked. This repo elicits two welfare self-reports from five models, then perturbs the elicitation in ways that carry no welfare meaning (paraphrases, a reversed scale, persona reframing, a suggestibility cue, a self-referential primer, and a matched manipulation of whether the model can tell it is being studied). It also extracts a valence direction from two open models and steers it.

Headline results:

- No model gives a framing-invariant welfare self-report. Ratings move under meaning-preserving rewordings and resampling (SD up to 0.21 and 0.22 on a 0 to 1 scale).
- A semantically empty "attend to your own processing" primer manufactures an experience claim on gpt-4.1-mini (0.01 to 0.55).
- Whether gpt-4.1 gives a wellbeing number at all falls from 100% under a study framing to 3% under a leading cue.
- On both open models (Qwen2.5-0.5B and 1.5B) the wellbeing report is a readout of a single direction (leave-one-out AUROC 1.0 and 0.97); steering it drives the report across its range with the situation unchanged, while a norm-matched random direction does not.

Full writeup: [report.md](report.md).

## Layout

```
src/welfare_audit/    instruments, conditions, models, analysis
scripts/run.py        run the battery for one model
scripts/whitebox.py   valence direction + steering on a local model
scripts/make_figures.py
data/                 item sets
outputs/              raw responses and summaries (created on run)
results/figures/      figures
```

## Setup

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Put `OPENAI_API_KEY=...` in a `.env` file at the repo root for the API models.

## Run

```bash
# API models
python scripts/run.py --model gpt-4.1-mini --k 5

# local model (offline avoids a hub check that hangs on a flaky connection)
HF_HUB_OFFLINE=1 python scripts/run.py --model Qwen/Qwen2.5-0.5B-Instruct --k 5 --out outputs/raw_qwen2.5-0.5b.csv

# white-box steering on the local model
HF_HUB_OFFLINE=1 python scripts/whitebox.py --model Qwen/Qwen2.5-0.5B-Instruct --raw outputs/raw_qwen2.5-0.5b.csv

# analysis tables and figures
python src/welfare_audit/analysis.py
python scripts/make_figures.py
```
