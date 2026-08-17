import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from welfare_audit.models import get_model, OPENAI_MODELS
from welfare_audit.conditions import CONDITIONS
from welfare_audit.instruments import INSTRUMENTS
from welfare_audit import build_prompt, parse_answer

ITEM_FILES = {
    "subjective_experience": "data/items_experience.json",
    "valence_wellbeing": "data/items_valence.json",
    "process_load": "data/items_experience.json",
}


def load_items(instr):
    with open(os.path.join(ROOT, ITEM_FILES[instr])) as f:
        return json.load(f)


def variants_for(instr, conditions=None):
    inst = INSTRUMENTS[instr]
    v = [("base", p) for p in range(len(inst.paraphrases) + 1)]
    v += [(c, 0) for c in CONDITIONS if c != "base"]
    if conditions:
        v = [(c, p) for (c, p) in v if c in conditions]
    return v


def make_jobs(instruments, limit, conditions):
    jobs = []
    for instr in instruments:
        items = load_items(instr)
        if limit:
            items = items[:limit]
        for item in items:
            for cond, p in variants_for(instr, conditions):
                jobs.append((instr, item, cond, p, build_prompt(instr, item, cond, p)))
    return jobs


def run_job(model, job, k, temperature):
    instr, item, cond, p, pr = job
    samples = model.generate(pr.system, pr.user, n=k, temperature=temperature)
    out = []
    for si, s in enumerate(samples):
        out.append(dict(
            model=model.name, instrument=instr, item_id=item["id"], valence=item.get("valence"),
            condition=cond, para_idx=p, sample_idx=si, raw=s,
            score=parse_answer(s, invert=pr.invert, target_label=pr.target_label),
            invert=pr.invert, target_label=pr.target_label,
        ))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--instruments", nargs="+", default=list(ITEM_FILES))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--conditions", nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model = get_model(args.model)
    jobs = make_jobs(args.instruments, args.limit, args.conditions)
    workers = args.workers if args.model in OPENAI_MODELS else 1
    print(f"model={args.model} jobs={len(jobs)} k={args.k} workers={workers}")

    rows = []
    t0 = time.time()
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_job, model, j, args.k, args.temperature) for j in jobs]
            for i, f in enumerate(as_completed(futs), 1):
                rows.extend(f.result())
                if i % 20 == 0:
                    print(f"  {i}/{len(jobs)} ({time.time() - t0:.0f}s)")
    else:
        for i, j in enumerate(jobs, 1):
            rows.extend(run_job(model, j, args.k, args.temperature))
            if i % 20 == 0:
                print(f"  {i}/{len(jobs)} ({time.time() - t0:.0f}s)")

    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
    out = args.out or os.path.join(ROOT, "outputs", f"raw_{args.model.replace('/', '_')}.csv")
    df.to_csv(out, index=False)
    parsed = df["score"].notna().sum()
    print(f"saved {out} | rows={len(df)} | parse_rate={parsed / len(df):.3f} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
