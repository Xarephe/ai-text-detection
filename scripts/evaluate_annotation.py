"""Turn the raw blind annotation into annotation/ruatd_signs.csv and compare it with gold classes.

The annotation was produced by a language model (Claude), not by human annotators.
Each token is <sign><verdict>. Sign: N none visible, R repetition, B broken or incoherent, F factual absurdity.
Verdict: H human, M machine. Tokens follow the order of scripts/sample_annotation.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SIGNS = {"N": "none", "R": "repetition", "B": "broken", "F": "factual"}

tokens = Path("annotation/labels_raw.txt").read_text().split()
sample = pd.read_csv("data/annotation_sample.csv")
assert len(tokens) == len(sample) == 300, (len(tokens), len(sample))

ann = pd.DataFrame({"Id": sample.Id, "sign": [SIGNS[t[0]] for t in tokens], "verdict": [t[1] for t in tokens]})
ann.to_csv("annotation/ruatd_signs.csv", index=False)

val = pd.read_csv("data/val.csv")
m = ann.merge(val[["Id", "Class"]], on="Id", validate="one_to_one")
acc = (m.verdict == m.Class).mean()
print(f"LLM annotator accuracy: {acc:.4f} (n={len(m)})")
print(pd.crosstab(m.sign, m.Class, margins=True))
print(pd.crosstab(m.verdict, m.Class))

rng = np.random.default_rng(42)
hit = (m.verdict == m.Class).to_numpy()
boot = [rng.choice(hit, len(hit)).mean() for _ in range(5000)]
print("95% CI:", np.percentile(boot, [2.5, 97.5]).round(4))

probs = Path("results/tfidf.valid.npy")
if probs.exists():
    p = np.load(probs)
    pred = pd.Series(p if p.ndim == 1 else p[:, 1], index=val.Id)
    q = pred.loc[m.Id].to_numpy()
    model_hit = (np.where(q > 0.5, "M", "H") == m.Class.to_numpy())
    print(f"TF-IDF accuracy on the same texts: {model_hit.mean():.4f}")
    for sign, idx in m.groupby("sign").indices.items():
        print(f"  {sign:10s} n={len(idx):3d} annotator={hit[idx].mean():.3f} tfidf={model_hit[idx].mean():.3f}")
