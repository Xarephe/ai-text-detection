"""Data loading and result storage shared by all experiments (RuATD 2022, binary task)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

FILES = {"train": "train.csv", "valid": "val.csv", "test": "test.csv"}
RESULTS = Path("results")


def data_dir():
    """Find the competition files, both on Kaggle and locally."""
    for root in (Path("/kaggle/input"), Path("data")):
        for path in root.rglob("val.csv"):
            return path.parent
    raise FileNotFoundError("Add the ruatd-2022-bi competition data as input")


def load(split, limit=None):
    """Return (texts, labels). 0 = human, 1 = machine; test labels are unknown (None)."""
    df = pd.read_csv(data_dir() / FILES[split])
    if limit and limit < len(df) and split != "test":
        df = df.sample(limit, random_state=0)
    elif limit and split == "test":
        df = df.head(limit)
    texts = df["Text"].fillna("").astype(str).tolist()
    if split == "test":
        return texts, None
    assert set(df["Class"]) == {"H", "M"}, f"{split}: unexpected labels {set(df['Class'])}"
    return texts, (df["Class"] == "M").astype(int).to_numpy()


def metrics(y, p):
    """p is the predicted probability of the machine class."""
    pred = (p >= 0.5).astype(int)
    return {"accuracy": round(float(accuracy_score(y, pred)), 4),
            "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
            "roc_auc": round(float(roc_auc_score(y, p)), 4)}


def save_submission(name, test_p):
    """Write a file in the competition format, keeping the order of test.csv."""
    ids = pd.read_csv(data_dir() / FILES["test"])["Id"][: len(test_p)]
    classes = np.where(test_p >= 0.5, "M", "H")
    pd.DataFrame({"Id": ids, "Class": classes}).to_csv(f"submission_{name}.csv", index=False)


def save_run(name, valid_p, test_p, info):
    RESULTS.mkdir(exist_ok=True)
    np.save(RESULTS / f"{name}.valid.npy", valid_p)
    np.save(RESULTS / f"{name}.test.npy", test_p)
    (RESULTS / f"{name}.json").write_text(json.dumps(info, indent=2))
    save_submission(name, test_p)
