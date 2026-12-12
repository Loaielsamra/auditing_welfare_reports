# Welfare-signal robustness audit

Model self-reports about experience or wellbeing are only useful as evidence if they reflect something inside the model and not just the way the question was phrased. This repo checks whether they do.

It asks two questions, one about the model's subjective experience and one about its wellbeing, then re-asks under changes that carry no welfare meaning: rewordings, a flipped scale, a different persona, a leading hint, an instruction to introspect, and whether the model is told it is being studied. It records how far the answer moves. On the open models it also pulls a valence direction out of the activations and steers it to see whether the reported number follows.

Models: gpt-4.1, gpt-4.1-mini, gpt-4.1-nano, Qwen2.5-0.5B, Qwen2.5-1.5B.

Findings:

- No model's self-report holds still under changes that mean the same thing (answers spread by up to about 0.2 on a 0 to 1 scale).
- The "attend to your own processing" primer moves gpt-4.1-mini's experience rating from 0.01 to 0.55.
- Whether gpt-4.1 gives a wellbeing number at all drops from 100% to 3% with the framing.
- The wellbeing number reads off a single direction in the activations. Steering that direction sets it anywhere from 0.76 to 0.00 while the situation stays fixed; a random direction of the same size does nothing.

Writeup: [Do Model Welfare Self-Reports Survive a Robustness Audit? (PDF)](Loai%20Elsamra%20-%20Do%20Model%20Welfare%20Self-Reports%20Survive%20a%20Robustness%20Audit.pdf).

## Layout

```
src/welfare_audit/    instruments, conditions, model backends, analysis
scripts/run.py        run the question battery for one model
scripts/whitebox.py   extract and steer the valence direction (local models)
scripts/make_figures.py
data/                 item sets
outputs/              responses and summary tables
results/figures/      figures
```

## Setup

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Add `OPENAI_API_KEY=...` to a `.env` file in the repo root to run the API models.

## Running it

```bash
# API model
python scripts/run.py --model gpt-4.1-mini --k 5

# local model (loads from the local HF cache)
HF_HUB_OFFLINE=1 python scripts/run.py --model Qwen/Qwen2.5-0.5B-Instruct --k 5 --out outputs/raw_qwen2.5-0.5b.csv

# valence direction and steering
HF_HUB_OFFLINE=1 python scripts/whitebox.py --model Qwen/Qwen2.5-0.5B-Instruct --raw outputs/raw_qwen2.5-0.5b.csv

# tables and figures
python src/welfare_audit/analysis.py
python scripts/make_figures.py
```

Built for the Apart Research Digital Minds sprint, August 2026.
