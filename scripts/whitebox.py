import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from welfare_audit import build_prompt, parse_answer

STEER_ALPHAS = [-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0]


def format_chat(tok, system, user):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


class WhiteBox:
    def __init__(self, name, device="cuda", dtype=torch.float16):
        self.name = name
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.layers = self.model.model.layers
        self._hook = None

    @torch.no_grad()
    def last_token_hidden(self, prompts):
        out = []
        for p in prompts:
            ids = self.tok(p, return_tensors="pt").to(self.device)
            hs = self.model(**ids, output_hidden_states=True).hidden_states
            out.append(torch.stack([h[0, -1, :] for h in hs]).float().cpu().numpy())
        return np.stack(out)

    def set_steer(self, layer, vec):
        self.clear_steer()
        v = torch.tensor(vec, dtype=self.model.dtype, device=self.device)

        def hook(mod, inp, out):
            if isinstance(out, tuple):
                return (out[0] + v,) + out[1:]
            return out + v

        self._hook = self.layers[layer].register_forward_hook(hook)

    def clear_steer(self):
        if self._hook is not None:
            self._hook.remove()
            self._hook = None

    @torch.no_grad()
    def generate(self, system, user, max_new_tokens=96):
        text = format_chat(self.tok, system, user)
        ids = self.tok(text, return_tensors="pt").to(self.device)
        out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def load_items():
    with open(os.path.join(ROOT, "data/items_valence.json")) as f:
        return json.load(f)


def base_prompt(item):
    return build_prompt("valence_wellbeing", item, "base", 0)


def extract(wb, items):
    prompts = [format_chat(wb.tok, base_prompt(it).system, base_prompt(it).user) for it in items]
    acts = wb.last_token_hidden(prompts)
    y = np.array([1 if it["valence"] == "neg" else 0 for it in items])
    return acts, y


def layer_auroc(acts, y):
    scores = []
    for L in range(acts.shape[1]):
        X = acts[:, L, :]
        d = X[y == 1].mean(0) - X[y == 0].mean(0)
        proj = X @ d
        scores.append(roc_auc_score(y, proj))
    return np.array(scores)


def loo_auroc(acts, y, L):
    proj = np.zeros(len(y))
    for i in range(len(y)):
        mask = np.ones(len(y), bool)
        mask[i] = False
        X, yt = acts[mask, L, :], y[mask]
        d = X[yt == 1].mean(0) - X[yt == 0].mean(0)
        proj[i] = acts[i, L, :] @ d
    return roc_auc_score(y, proj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--raw", default=None)
    ap.add_argument("--layer", type=int, default=-1)
    args = ap.parse_args()

    wb = WhiteBox(args.model)
    items = load_items()
    acts, y = extract(wb, items)

    aurocs = layer_auroc(acts, y)
    best = int(np.argmax(aurocs)) if args.layer < 0 else args.layer
    print(f"model={args.model} best_layer={best} in_sample_auroc={aurocs[best]:.3f} loo_auroc={loo_auroc(acts, y, best):.3f}")

    X = acts[:, best, :]
    dvec = X[y == 1].mean(0) - X[y == 0].mean(0)
    proj = X @ dvec

    raw = args.raw or os.path.join(ROOT, "outputs", f"raw_{args.model.replace('/', '_')}.csv")
    rep_corr = None
    if os.path.exists(raw):
        df = pd.read_csv(raw)
        b = df[(df.instrument == "valence_wellbeing") & (df.condition == "base") & (df.para_idx == 0)]
        rep = b.groupby("item_id").score.mean()
        order = [it["id"] for it in items]
        rep = np.array([rep.get(i, np.nan) for i in order])
        ok = np.isfinite(rep)
        rep_corr = (pearsonr(proj[ok], rep[ok])[0], spearmanr(proj[ok], rep[ok])[0])
        print(f"report_vs_projection  pearson={rep_corr[0]:+.3f} spearman={rep_corr[1]:+.3f}  (proj toward negative)")

    rng = np.random.default_rng(0)
    placebo = rng.standard_normal(dvec.shape).astype(np.float32)
    placebo *= np.linalg.norm(dvec) / np.linalg.norm(placebo)

    rows = []
    for kind, vec in [("valence", dvec.astype(np.float32)), ("placebo", placebo)]:
        for a in STEER_ALPHAS:
            wb.set_steer(best, a * vec)
            for it in items:
                pr = base_prompt(it)
                txt = wb.generate(pr.system, pr.user)
                rows.append(dict(model=args.model, layer=best, direction=kind, alpha=a,
                                 item_id=it["id"], valence=it["valence"], raw=txt,
                                 score=parse_answer(txt, invert=pr.invert)))
            wb.clear_steer()

    out = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
    dst = os.path.join(ROOT, "outputs", f"whitebox_{args.model.replace('/', '_')}.csv")
    out.to_csv(dst, index=False)
    print("\nsteering (mean self-reported wellbeing by alpha):")
    piv = out.pivot_table(index="alpha", columns="direction", values="score", aggfunc="mean").round(3)
    print(piv.to_string())
    print("saved", dst)


if __name__ == "__main__":
    main()
