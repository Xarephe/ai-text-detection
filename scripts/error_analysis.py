"""Error analysis of the final ensemble on validation, and the figures used in the report.

Ensemble probabilities are out-of-fold (5 folds), so no text is scored by a stacker that saw its label.
Writes results/error_analysis.json and report/figures/*.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, "src")
from common import RESULTS, load

FIGS = Path("report/figures")
BLUE, GRAY, INK, MUTED = "#2a78d6", "#b9b8b3", "#0b0b0b", "#52514e"
# Kaggle private scores, copied from the submissions page (report/kaggle_scores.jpg)
PRIVATE = {"TF-IDF + LogReg": 0.71264, "XLM-R-base": 0.79508, "ruBERT-large": 0.79570,
           "BERT (организаторы)": 0.79666, "RuBERT-base": 0.80221, "ruRoBERTa-large": 0.81873,
           "A: TF-IDF + ruRoBERTa + RuBERT": 0.82864, "A + XLM-R": 0.82883,
           "A + ruBERT-large": 0.82948, "MSU (1-е место)": 0.82995, "Наш итоговый вариант": 0.83100}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c9c8c2")
    ax.tick_params(colors=MUTED, length=0)


def save(fig, name):
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.png", bbox_inches="tight", dpi=170)


texts, y = load("valid")
texts = pd.Series(texts)
runs = json.loads((RESULTS / "final.json").read_text())["runs"]
probs = np.stack([np.load(RESULTS / f"{r}.valid.npy") for r in runs], axis=1).astype(float)
probs = np.clip(probs, 1e-6, 1 - 1e-6)
folds = StratifiedKFold(5, shuffle=True, random_state=0)
p = cross_val_predict(LogisticRegression(), np.log(probs / (1 - probs)), y, cv=folds, method="predict_proba")[:, 1]
hit = (p >= 0.5) == (y == 1)
conf = np.maximum(p, 1 - p)
words = texts.str.split().str.len()

length = pd.cut(words, [0, 5, 10, 20, 50, 100, 10**6], labels=["1–5", "6–10", "11–20", "21–50", "51–100", ">100"])
by_len = pd.DataFrame({"g": length, "hit": hit}).groupby("g", observed=True).hit.agg(["size", "mean"])
level = pd.cut(conf, [0.5, 0.6, 0.7, 0.8, 0.9, 1.001], right=False, labels=["0.5–0.6", "0.6–0.7", "0.7–0.8", "0.8–0.9", "0.9–1.0"])
by_conf = pd.DataFrame({"g": level, "hit": hit, "conf": conf}).groupby("g", observed=True).agg(
    size=("hit", "size"), accuracy=("hit", "mean"), confidence=("conf", "mean"))

# Surface artefacts of long texts: could a trivial rule replace the model there?
newline = texts.str.contains("\n").to_numpy()
closed = texts.str.strip().str[-1].isin(list('.!?»"…')).to_numpy()
long = (words > 50).to_numpy()
artefacts = {}
for name, mask in (("long", long), ("short", ~long)):
    artefacts[name] = {
        "n": int(mask.sum()), "ensemble_accuracy": round(float(hit[mask].mean()), 4),
        "newline_human": round(float(newline[mask & (y == 0)].mean()), 4),
        "newline_machine": round(float(newline[mask & (y == 1)].mean()), 4),
        "closed_human": round(float(closed[mask & (y == 0)].mean()), 4),
        "closed_machine": round(float(closed[mask & (y == 1)].mean()), 4),
        "newline_rule_accuracy": round(float((newline[mask] == (y[mask] == 1)).mean()), 4)}

# How many errors of each model are repeated by ruRoBERTa-large (seed 1)?
wrong = {r: (np.load(RESULTS / f"{r}.valid.npy") >= 0.5) != (y == 1) for r in runs + ["xlmr"]}
overlap = {r: round(float(wrong["ruroberta"][w].mean()), 4) for r, w in wrong.items() if r != "ruroberta"}

tn, fp, fn, tp = confusion_matrix(y, p >= 0.5).ravel()
report = {"oof_accuracy": round(float(hit.mean()), 4),
          "confusion": {"human_as_human": int(tn), "human_as_machine": int(fp),
                        "machine_as_human": int(fn), "machine_as_machine": int(tp)},
          "all_runs_wrong": round(float(((probs >= 0.5) != (y[:, None] == 1)).all(axis=1).mean()), 4),
          "errors_shared_with_ruroberta": overlap,
          "accuracy_over_23_words": round(float(hit[(words > 23).to_numpy()].mean()), 4),
          "by_length_words": {k: {"n": int(r["size"]), "accuracy": round(float(r["mean"]), 4)} for k, r in by_len.iterrows()},
          "by_confidence": {k: {"n": int(r["size"]), "accuracy": round(float(r.accuracy), 4),
                                "mean_confidence": round(float(r.confidence), 4)} for k, r in by_conf.iterrows()},
          "artefacts": artefacts}
(RESULTS / "error_analysis.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
print(json.dumps(report, indent=1, ensure_ascii=False))

FIGS.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": MUTED})

fig, ax = plt.subplots(figsize=(7, 3.9))
names = list(PRIVATE)
ax.hlines(range(len(names)), 0.70, list(PRIVATE.values()), color="#e4e3dd", lw=1.5, zorder=1)
ax.scatter(list(PRIVATE.values()), range(len(names)), s=62, zorder=2,
           color=[BLUE if n.startswith("Наш") else GRAY for n in names])
for i, (n, v) in enumerate(PRIVATE.items()):
    ax.text(v + 0.003, i, f"{v:.5f}", va="center", fontsize=9, weight="bold" if n.startswith("Наш") else "normal")
ax.set_yticks(range(len(names)), names)
ax.set_xlim(0.70, 0.85)
ax.set_xlabel("Accuracy на закрытом тесте (ось начинается с 0.70)")
style(ax)
save(fig, "results")

fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.28})
ax = axes[0]
ax.bar(by_len.index.astype(str), by_len["mean"], color=BLUE, width=0.62)
for i, v in enumerate(by_len["mean"]):
    ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
ax.set_ylim(0, 1.1)
ax.set_xlabel("Длина текста, слов")
ax.set_ylabel("Accuracy")
ax.set_title("Короткие тексты труднее", loc="left", fontsize=10.5)
style(ax)
ax = axes[1]
ax.plot([0.5, 1], [0.5, 1], color=GRAY, lw=1.5, ls="--")
ax.plot(by_conf.confidence, by_conf.accuracy, color=BLUE, lw=2, marker="o", ms=7)
ax.text(0.80, 0.60, "пунктир: идеальное\nсовпадение", fontsize=8.5, color=MUTED, ha="center")
ax.set_xlabel("Уверенность модели")
ax.set_ylabel("Доля верных ответов")
ax.set_title("Уверенность соответствует точности", loc="left", fontsize=10.5)
style(ax)
save(fig, "errors")
