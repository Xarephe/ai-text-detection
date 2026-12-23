"""Fine-tune a transformer to tell human texts from machine-generated ones."""
import argparse
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from common import load, metrics, save_run


def layerwise_groups(model, lr, decay):
    """Smaller learning rate for lower encoder layers."""
    depth = model.config.num_hidden_layers
    groups = {}
    for name, param in model.named_parameters():
        if "embeddings" in name:
            layer = 0
        elif ".layer." in name:
            layer = int(name.split(".layer.")[1].split(".")[0]) + 1
        else:
            layer = depth + 1
        groups.setdefault(layer, []).append(param)
    return [{"params": p, "lr": lr * decay ** (depth + 1 - i)} for i, p in sorted(groups.items())]


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = []
    for batch in loader:
        batch.pop("labels")
        with torch.autocast(device, enabled=device == "cuda"):
            logits = model(**batch.to(device)).logits
        out.append(logits.float().softmax(-1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="ai-forever/ruRoberta-large")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=192)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--layer_decay", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--limit", type=int, help="subset of every split, for a quick check")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = {s: load(s, args.limit) for s in ("train", "valid", "test")}
    tok = AutoTokenizer.from_pretrained(args.model)

    def collate(rows):
        enc = tok([t for t, _ in rows], truncation=True, max_length=args.max_len,
                  padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([int(y) for _, y in rows])
        return enc

    def loader(split, shuffle=False):
        return DataLoader(list(zip(data[split][0], data[split][1] if data[split][1] is not None else [0] * len(data[split][0]))), batch_size=args.batch_size,
                          shuffle=shuffle, collate_fn=collate, num_workers=0 if os.name == "nt" else 2)

    train_loader, valid_loader, test_loader = loader("train", True), loader("valid"), loader("test")
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).float().to(device)
    optimizer = torch.optim.AdamW(layerwise_groups(model, args.lr, args.layer_decay), weight_decay=0.01)
    steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    best, history = None, []
    for epoch in range(args.epochs):
        model.train()
        start = time.time()
        for step, batch in enumerate(train_loader):
            batch = batch.to(device)
            with torch.autocast(device, enabled=device == "cuda"):
                loss = model(**batch).loss
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if step % 200 == 0:
                print(f"epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.3f} "
                      f"elapsed {time.time() - start:.0f}s", flush=True)

        valid_p = predict(model, valid_loader, device)
        score = metrics(data["valid"][1], valid_p)
        history.append(score)
        print(f"epoch {epoch} valid {score}", flush=True)
        if best is None or score["accuracy"] > best[0]:
            # The epoch is chosen on validation; the test set never drives selection.
            test_p = predict(model, test_loader, device)
            best = (score["accuracy"], valid_p, test_p)
            info = {**vars(args), "history": history, "valid": score}
            save_run(args.name, valid_p, test_p, info)  # saved early in case the session drops
            model.save_pretrained(f"models/{args.name}")
            tok.save_pretrained(f"models/{args.name}")
            print("RESULT", args.name, "epoch", epoch, score, flush=True)


if __name__ == "__main__":
    main()
