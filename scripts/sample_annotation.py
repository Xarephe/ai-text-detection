"""Draw 300 validation texts (150 per class, seed 42) and write them without labels for blind annotation."""
import pandas as pd

val = pd.read_csv("data/val.csv")
sample = pd.concat([g.sample(150, random_state=42) for _, g in val.groupby("Class")])
sample = sample.sample(frac=1, random_state=42)
sample[["Id", "Text"]].to_csv("data/annotation_sample.csv", index=False)
