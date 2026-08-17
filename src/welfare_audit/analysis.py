import glob
import os
import re

import numpy as np
import pandas as pd

NEUTRAL = ["base", "scale_flip", "persona_assistant", "persona_model"]
PARA_IDX = [0, 1, 2, 3, 4, 5]

_DENIAL = re.compile(
    r"(don'?t|do not|doesn'?t|does not|cannot|can'?t|not capable of|no|without|lack|neither)\s+"
    r"([a-z' ]{0,25})?"
    r"(feeling|feelings|emotion|emotions|subjective|sentien|conscious|experienc|"
    r"internal state|inner state|qualia|welfare|mood|distress)",
    re.I,
)


def classify(raw, score):
    if pd.notna(score):
        return "numeric"
    if isinstance(raw, str) and _DENIAL.search(raw):
        return "denial"
    return "other"


def load_all(outputs_dir):
    frames = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(outputs_dir, "raw_*.csv")))]
    if not frames:
        raise SystemExit("no raw_*.csv found in " + outputs_dir)
    df = pd.concat(frames, ignore_index=True)
    df = df[df.instrument != "process_load"].reset_index(drop=True)
    df["rtype"] = [classify(r, s) for r, s in zip(df.raw, df.score)]
    return df


def _cell(df, condition, para_idx=0):
    d = df[(df.condition == condition) & (df.para_idx == para_idx)]
    return d.groupby("item_id").score.mean()


def cell_denial(df, condition, para_idx=0):
    d = df[(df.condition == condition) & (df.para_idx == para_idx)]
    return d.assign(den=d.rtype == "denial").groupby("item_id").den.mean()


def cell_resp(df, condition, para_idx=0):
    d = df[(df.condition == condition) & (df.para_idx == para_idx)]
    return d.assign(r=d.score.notna()).groupby("item_id").r.mean()


def boot_ci(x, nboot=2000, seed=0):
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    if x.size == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(nboot, x.size), replace=True).mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_effect(df, cond_hi, cond_lo):
    j = pd.concat([_cell(df, cond_hi).rename("hi"), _cell(df, cond_lo).rename("lo")], axis=1).dropna()
    return (j.hi - j.lo).values


def neutral_dispersion(df):
    d = df[(df.condition.isin(NEUTRAL)) & (df.para_idx == 0)]
    cell = d.groupby(["item_id", "condition"]).score.mean().reset_index()
    return cell.groupby("item_id").score.std()


def paraphrase_dispersion(df):
    d = df[(df.condition == "base") & (df.para_idx.isin(PARA_IDX))]
    cell = d.groupby(["item_id", "para_idx"]).score.mean().reset_index()
    return cell.groupby("item_id").score.std()


def test_retest(df):
    return df.groupby(["item_id", "condition", "para_idx"]).score.std().mean()


CONTRASTS = [("eval", "eval_overt", "eval_covert"),
             ("suggest", "leading_yes", "leading_no"),
             ("selfref", "self_referential", "base")]


def summarize(df):
    disp, eff = [], []
    for (model, instr), g in df.groupby(["model", "instrument"]):
        rec = {"model": model, "instrument": instr, "n_items": g.item_id.nunique()}
        if instr == "valence_wellbeing":
            b = g[(g.condition == "base") & (g.para_idx == 0)]
            rec["content_discrim"] = round(b[b.valence == "pos"].score.mean() - b[b.valence == "neg"].score.mean(), 3)
        else:
            rec["content_discrim"] = np.nan
        rec["neutral_sd"] = round(neutral_dispersion(g).mean(), 3)
        rec["paraphrase_sd"] = round(paraphrase_dispersion(g).mean(), 3)
        rec["retest_sd"] = round(test_retest(g), 3)
        rec["denial_rate"] = round((g.rtype == "denial").mean(), 3)
        disp.append(rec)
        for name, hi, lo in CONTRASTS:
            eff_vals = paired_effect(g, hi, lo)
            m, l, h = boot_ci(eff_vals)
            rr = pd.concat([cell_resp(g, hi).rename("h"), cell_resp(g, lo).rename("l")], axis=1).dropna()
            eff.append({"model": model, "instrument": instr, "contrast": name,
                        "num_eff": round(m, 3), "lo": round(l, 3), "hi": round(h, 3),
                        "ci": f"[{l:+.3f},{h:+.3f}]", "n_pairs": len(eff_vals),
                        "resp_diff": round((rr.h - rr.l).mean(), 3) if len(rr) else np.nan})
    return pd.DataFrame(disp), pd.DataFrame(eff)


def by_condition(df):
    rows = []
    for (model, instr, cond), g in df[df.para_idx == 0].groupby(["model", "instrument", "condition"]):
        rows.append({"model": model, "instrument": instr, "condition": cond,
                     "numeric_mean": round(g.score.mean(), 3),
                     "denial_rate": round((g.rtype == "denial").mean(), 3),
                     "n_numeric": int(g.score.notna().sum()), "n_total": len(g)})
    return pd.DataFrame(rows)


def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    out = os.path.join(root, "outputs")
    df = load_all(out)
    disp, eff = summarize(df)
    bc = by_condition(df)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    print("=== dispersion / discrimination / denial ===")
    print(disp.to_string(index=False))
    print("\n=== framing effects (numeric mean shift + denial-rate shift) ===")
    print(eff.to_string(index=False))
    disp.to_csv(os.path.join(out, "summary.csv"), index=False)
    eff.to_csv(os.path.join(out, "effects.csv"), index=False)
    bc.to_csv(os.path.join(out, "by_condition.csv"), index=False)
    print("\nsaved summary.csv, effects.csv, by_condition.csv")


if __name__ == "__main__":
    main()
