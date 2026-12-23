"""Demo: is this text written by a person or by a model?"""
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

path = "models/ruroberta"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForSequenceClassification.from_pretrained(path).eval()
enc = tok(" ".join(sys.argv[1:]), truncation=True, max_length=192, return_tensors="pt")
with torch.no_grad():
    p = model(**enc).logits.softmax(-1)[0, 1].item()
print(f"Нейросеть: {p:.1%}  |  Человек: {1 - p:.1%}")
