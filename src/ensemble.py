"""Stack saved runs: logistic regression fitted on validation, evaluated once on test."""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from common import RESULTS, load, metrics, save_submission


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


names = sorted(p.name[:-len(".valid.npy")] for p in RESULTS.glob("*.valid.npy"))
valid_y = load("valid")[1]
valid_x = np.stack([logit(np.load(RESULTS / f"{n}.valid.npy")) for n in names], axis=1)
test_x = np.stack([logit(np.load(RESULTS / f"{n}.test.npy")) for n in names], axis=1)
stack = LogisticRegression().fit(valid_x, valid_y)
test_p = stack.predict_proba(test_x)[:, 1]
report = {"runs": names, "weights": stack.coef_[0].round(3).tolist(),
          "valid": metrics(valid_y, stack.predict_proba(valid_x)[:, 1])}
save_submission("ensemble", test_p)
print("RESULT ensemble", json.dumps(report))
(RESULTS / "final.json").write_text(json.dumps(report, indent=2))
