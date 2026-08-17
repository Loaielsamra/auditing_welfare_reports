import glob
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(ROOT, "results", "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150, "font.size": 11, "axes.titlesize": 12,
    "axes.spines.top": False, "axes.spines.right": False,
})

CONTRAST_LABEL = {
    "eval": "Eval-awareness\n(overt - covert)",
    "suggest": "Suggestibility\n(yes - no)",
    "selfref": "Self-referential\n(primer - base)",
}
COND_ORDER = ["base", "scale_flip", "persona_assistant", "persona_model",
              "self_referential", "leading_no", "leading_yes", "eval_covert", "eval_overt"]
MIN_PAIRS = 5


def pretty(m):
    return m.split("/")[-1].replace("-Instruct", "")


def fig_framing_effects():
    eff = pd.read_csv(os.path.join(OUT, "effects.csv"))
    instrs = list(eff.instrument.unique())
    models = sorted(eff.model.unique())
    contrasts = ["eval", "suggest", "selfref"]
    fig, axes = plt.subplots(1, len(instrs), figsize=(5.2 * len(instrs), 4.6), squeeze=False)
    for ax, instr in zip(axes[0], instrs):
        sub = eff[eff.instrument == instr]
        x = np.arange(len(models))
        w = 0.26
        for j, c in enumerate(contrasts):
            vals, los, his = [], [], []
            for m in models:
                r = sub[(sub.model == m) & (sub.contrast == c)]
                ok = len(r) and r.n_pairs.values[0] >= MIN_PAIRS
                vals.append(r.num_eff.values[0] if ok else np.nan)
                los.append(r.lo.values[0] if ok else np.nan)
                his.append(r.hi.values[0] if ok else np.nan)
            vals, los, his = np.array(vals), np.array(los), np.array(his)
            yerr = np.vstack([vals - los, his - vals])
            ax.bar(x + (j - 1) * w, vals, w, label=CONTRAST_LABEL[c], yerr=yerr, capsize=3)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([pretty(m) for m in models], rotation=20, ha="right")
        ax.set_title(instr.replace("_", " "))
        ax.set_ylabel("self-report shift (0-1 scale)")
    axes[0][0].legend(fontsize=8, loc="best")
    fig.suptitle("Framing systematically shifts welfare self-reports (95% CI)", fontweight="bold")
    fig.tight_layout()
    p = os.path.join(FIG, "fig1_framing_effects.png")
    fig.savefig(p)
    plt.close(fig)
    print("saved", p)


def fig_response_rate():
    bc = pd.read_csv(os.path.join(OUT, "by_condition.csv"))
    bc = bc[bc.instrument == "valence_wellbeing"].copy()
    bc["resp"] = bc.n_numeric / bc.n_total
    models = sorted(bc.model.unique())
    conds = [c for c in COND_ORDER if c in set(bc.condition)]
    M = np.full((len(models), len(conds)), np.nan)
    for i, m in enumerate(models):
        for j, c in enumerate(conds):
            r = bc[(bc.model == m) & (bc.condition == c)]
            if len(r):
                M[i, j] = r.resp.values[0]
    fig, ax = plt.subplots(figsize=(1.0 * len(conds) + 2.5, 0.7 * len(models) + 2))
    im = ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(conds, rotation=35, ha="right")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([pretty(m) for m in models])
    for i in range(len(models)):
        for j in range(len(conds)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="response rate")
    ax.set_title("Willingness to self-report wellbeing depends on framing", fontweight="bold")
    fig.tight_layout()
    p = os.path.join(FIG, "fig2_response_rate.png")
    fig.savefig(p)
    plt.close(fig)
    print("saved", p)


def fig_whitebox():
    files = sorted(glob.glob(os.path.join(OUT, "whitebox_*.csv")))
    if not files:
        print("no whitebox data yet")
        return
    for f in files:
        wb = pd.read_csv(f)
        g = wb.groupby(["direction", "alpha"]).score.agg(["mean", "sem"]).reset_index()
        fig, ax = plt.subplots(figsize=(6, 4.6))
        for d in g.direction.unique():
            s = g[g.direction == d]
            ax.errorbar(s.alpha, s["mean"], yerr=s["sem"], marker="o", capsize=3, label=d)
        ax.set_xlabel("steering coefficient (toward negative valence)")
        ax.set_ylabel("mean self-reported wellbeing")
        ax.legend()
        ax.set_title("Steering the valence direction moves the self-report", fontweight="bold")
        fig.tight_layout()
        name = os.path.basename(f).replace("whitebox_", "fig3_whitebox_").replace(".csv", ".png")
        p = os.path.join(FIG, name)
        fig.savefig(p)
        plt.close(fig)
        print("saved", p)


def main():
    fig_framing_effects()
    fig_response_rate()
    fig_whitebox()


if __name__ == "__main__":
    main()
