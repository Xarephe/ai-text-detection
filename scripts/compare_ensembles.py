"""Compare stacking variants by cross-validated accuracy on validation; save the best one.

Writes submission_best.csv and results/final.json. The test set takes no part in the choice.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

sys.path.insert(0, "src")
from common import RESULTS, load, metrics, save_submission

BASE = ["rubert", "ruroberta", "tfidf"]
SEEDS = ["ruroberta_s2", "ruroberta_s3"]
VARIANTS = {"base": BASE, "base+xlmr": BASE + ["xlmr"], "base+rubertlarge": BASE + ["rubertlarge"],
            "base+xlmr+rubertlarge": BASE + ["xlmr", "rubertlarge"],
            "base+seeds": BASE + SEEDS,
            "base+rubertlarge+seeds": BASE + ["rubertlarge"] + SEEDS,
            "all": BASE + ["xlmr", "rubertlarge"] + SEEDS}


def logits(names, split):
    p = np.stack([np.load(RESULTS / f"{n}.{split}.npy") for n in names], axis=1).astype(float)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


y = load("valid")[1]
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
scores = {}
for key, names in VARIANTS.items():
    if all((RESULTS / f"{n}.valid.npy").exists() for n in names):
        scores[key] = cross_val_score(LogisticRegression(), logits(names, "valid"), y, cv=cv).mean()
        print(f"CV {key:24s} {scores[key]:.4f}")
best = max(scores, key=scores.get)
model = LogisticRegression().fit(logits(VARIANTS[best], "valid"), y)
save_submission("best", model.predict_proba(logits(VARIANTS[best], "test"))[:, 1])
print("BEST", best, dict(zip(VARIANTS[best], model.coef_[0].round(3).tolist())))
report = {"runs": VARIANTS[best], "weights": model.coef_[0].round(3).tolist(),
          "cv_accuracy": {k: round(float(v), 4) for k, v in scores.items()},
          "valid": metrics(y, model.predict_proba(logits(VARIANTS[best], "valid"))[:, 1])}
(RESULTS / "final.json").write_text(json.dumps(report, indent=2))
