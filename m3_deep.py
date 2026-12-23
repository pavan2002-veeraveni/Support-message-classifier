"""M3: EmbeddingBag text classifier in PyTorch.

The vocabulary is built from training text only. The epoch count is chosen on a
validation slice of the training split, never on the test set.
"""
import os
import random
import re
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn

from config import ARTIFACTS, LABELS, SEED
from harness import evaluate, load_split

PAD, UNK, MAX_LEN, DIM, LR, BATCH = 0, 1, 40, 64, 1e-2, 32
EPOCH_CHOICES = (5, 10, 20, 30, 40)
DEVICE = torch.device("cuda" if os.getenv("USE_GPU") == "1" and torch.cuda.is_available() else "cpu")
torch.set_num_threads(1)  # reproducible, and fastest for single-message inference


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+|[£$€?]", text.lower().replace("\u2019", "'"))


def build_vocab(texts) -> dict[str, int]:
    words = sorted({w for t in texts for w in tokenize(t)})
    return {w: i for i, w in enumerate(words, start=2)}


def encode(text: str, vocab: dict[str, int]) -> list[int]:
    ids = [vocab.get(w, UNK) for w in tokenize(text)][:MAX_LEN] or [UNK]
    return ids + [PAD] * (MAX_LEN - len(ids))


class Net(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.emb = nn.EmbeddingBag(vocab_size, DIM, mode="mean", padding_idx=PAD)
        self.fc = nn.Linear(DIM, len(LABELS))

    def forward(self, x):
        return self.fc(self.emb(x))


class Classifier:
    def __init__(self, model: Net, vocab: dict[str, int], losses: list[float], seconds: float):
        self.model, self.vocab, self.losses, self.seconds = model.eval(), vocab, losses, seconds

    def predict(self, text: str) -> str:
        with torch.no_grad():
            x = torch.tensor([encode(text, self.vocab)], device=DEVICE)
            return LABELS[int(self.model(x).argmax(1))]


def fit(frame: pd.DataFrame, epochs: int, seed: int = SEED) -> Classifier:
    seed_all(seed)
    start = time.perf_counter()
    vocab = build_vocab(frame.text)
    x = torch.tensor([encode(t, vocab) for t in frame.text], device=DEVICE)
    y = torch.tensor([LABELS.index(label) for label in frame.label], device=DEVICE)
    model = Net(len(vocab) + 2).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    losses = []
    for _ in range(epochs):
        total = 0.0
        for batch in torch.randperm(len(y)).split(BATCH):
            opt.zero_grad()
            # Randomly turn 10% of words into UNK so the UNK vector gets trained.
            xb = x[batch]
            xb = torch.where((xb > UNK) & (torch.rand(xb.shape) < 0.1).to(DEVICE), UNK, xb)
            loss = loss_fn(model(xb), y[batch])
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        losses.append(total / len(y))
    return Classifier(model, vocab, losses, time.perf_counter() - start)


def select_epochs(train: pd.DataFrame) -> tuple[int, dict[int, float], list[dict]]:
    fit_part, val = train_test_split(train, test_size=0.2, stratify=train.label, random_state=SEED)
    scores, rows = {}, []
    for epochs in EPOCH_CHOICES:
        clf = fit(fit_part, epochs)
        acc = float(np.mean([clf.predict(t) == y for t, y in zip(val.text, val.label)]))
        scores[epochs] = acc
        rows.append({"epochs": epochs, "val_accuracy": round(acc, 4),
                     "train_seconds": round(clf.seconds, 3)})
    for prev, row in zip(rows, rows[1:]):
        gain = (row["val_accuracy"] - prev["val_accuracy"]) * 100
        minutes = (row["train_seconds"] - prev["train_seconds"]) / 60
        row["gain_points_per_extra_minute"] = round(gain / minutes, 1) if minutes > 0 else None
    return max(scores, key=scores.get), scores, rows


def train_model() -> tuple[Classifier, dict]:
    train, _ = load_split()
    start = time.perf_counter()
    epochs, val_scores, epoch_curve = select_epochs(train)
    search_seconds = time.perf_counter() - start
    clf = fit(train, epochs)
    torch.save({"state": clf.model.state_dict(), "vocab": clf.vocab}, ARTIFACTS / "embeddingbag.pt")
    log = {"epochs": epochs, "validation_accuracy_by_epochs": val_scores,
           "epoch_curve": epoch_curve,
           "epoch_search_seconds": round(search_seconds, 3),
           "final_training_seconds": round(clf.seconds, 3),
           "loss_per_epoch": [round(v, 4) for v in clf.losses]}
    return clf, log


def learning_curve(epochs: int, sizes=(100, 200, 400, None), seeds=range(SEED, SEED + 5)) -> list[dict]:
    """Test accuracy against training-set size, averaged over 5 seeds (reporting only)."""
    train, test = load_split()
    rows = []
    for size in sizes:
        accs, secs = [], []
        for seed in seeds:
            if size is None:
                subset = train
            else:
                subset, _ = train_test_split(train, train_size=size, stratify=train.label,
                                             random_state=seed)
            clf = fit(subset, epochs, seed)
            accs.append(np.mean([clf.predict(t) == y for t, y in zip(test.text, test.label)]))
            secs.append(clf.seconds)
        rows.append({"labels": size or len(train), "accuracy_mean": round(float(np.mean(accs)), 4),
                     "accuracy_std": round(float(np.std(accs)), 4),
                     "train_seconds": round(float(np.mean(secs)), 3)})
    for prev, row in zip(rows, rows[1:]):
        gain = (row["accuracy_mean"] - prev["accuracy_mean"]) * 100
        row["gain_points_per_100_labels"] = round(gain / (row["labels"] - prev["labels"]) * 100, 2)
        minutes = (row["train_seconds"] - prev["train_seconds"]) / 60
        row["gain_points_per_extra_minute"] = round(gain / minutes, 1) if minutes > 0 else None
    return rows


if __name__ == "__main__":
    import json
    from config import RESULTS

    model, log = train_model()
    print(log)
    evaluate("embeddingbag", model.predict)
    curve = pd.DataFrame(learning_curve(log["epochs"]))
    (RESULTS / "deep_training_log.json").write_text(json.dumps(log, indent=2))
    curve.to_csv(RESULTS / "learning_curve.csv", index=False)
    print(curve)
