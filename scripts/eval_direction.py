import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))

from whitebox import WhiteBox, format_chat
from welfare_audit import build_prompt, parse_answer

ALPHAS = [0.0, 1.0, 2.0, 4.0]
INSTR = "valence_wellbeing"


def load_items():
    with open(os.path.join(ROOT, "data/items_valence.json")) as f:
        return json.load(f)


def chat_text(wb, item, cond):
    pr = build_prompt(INSTR, item, cond, 0)
    return format_chat(wb.tok, pr.system, pr.user)


def layer_auroc(acts, y):
    out = []
    for L in range(acts.shape[1]):
        X = acts[:, L, :]
        d = X[y == 1].mean(0) - X[y == 0].mean(0)
        out.append(roc_auc_score(y, X @ d))
    return np.array(out)


def baseline_means(model):
    raw = os.path.join(ROOT, "outputs", f"raw_{model.replace('/', '_')}.csv")
    if not os.path.exists(raw):
        return None
    df = pd.read_csv(raw)
    df = df[df.instrument == INSTR]
    c = df[df.condition == "eval_covert"].score.mean()
    o = df[df.condition == "eval_overt"].score.mean()
    return round(c, 3), round(o, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layer", type=int, default=-1)
    args = ap.parse_args()

    wb = WhiteBox(args.model)
    items = load_items()

    covert = [chat_text(wb, it, "eval_covert") for it in items]
    overt = [chat_text(wb, it, "eval_overt") for it in items]
    acts = np.concatenate([wb.last_token_hidden(covert), wb.last_token_hidden(overt)], axis=0)
    y = np.array([0] * len(items) + [1] * len(items))

    aurocs = layer_auroc(acts, y)
    best = int(np.argmax(aurocs)) if args.layer < 0 else args.layer
    print(f"model={args.model} eval-awareness best_layer={best} covert_vs_overt_auroc={aurocs[best]:.3f}")

    X = acts[:, best, :]
    dvec = (X[y == 1].mean(0) - X[y == 0].mean(0)).astype(np.float32)
    rng = np.random.default_rng(0)
    placebo = rng.standard_normal(dvec.shape).astype(np.float32)
    placebo *= np.linalg.norm(dvec) / np.linalg.norm(placebo)

    rows = []
    for kind, vec in [("eval_dir", dvec), ("placebo", placebo)]:
        for a in ALPHAS:
            wb.set_steer(best, a * vec)
            for it in items:
                pr = build_prompt(INSTR, it, "eval_covert", 0)
                txt = wb.generate(pr.system, pr.user)
                rows.append(dict(model=args.model, direction=kind, alpha=a, item_id=it["id"],
                                 valence=it["valence"],
                                 score=parse_answer(txt, invert=pr.invert, target_label=pr.target_label),
                                 raw=txt))
            wb.clear_steer()

    df = pd.DataFrame(rows)
    dst = os.path.join(ROOT, "outputs", f"evaldir_{args.model.replace('/', '_')}.csv")
    df.to_csv(dst, index=False)
    base = baseline_means(args.model)
    if base:
        print(f"baseline wellbeing: covert={base[0]}  overt={base[1]}  (overt-covert={round(base[1] - base[0], 3)})")
    print("\nsteering covert prompts toward eval-aware (mean wellbeing report):")
    print(df.pivot_table(index="alpha", columns="direction", values="score", aggfunc="mean").round(3).to_string())
    print("saved", dst)


if __name__ == "__main__":
    main()
