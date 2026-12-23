"""One evaluation harness for every classifier: same split, seed, metrics and timing."""
import json
import time
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from config import DATA, LABELS, RESULTS, SEED

ERROR = "__error__"


def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified 80/20 split, fully determined by data/messages.csv and SEED."""
    df = pd.read_csv(DATA / "messages.csv")
    train, test = train_test_split(df, test_size=0.2, stratify=df.label, random_state=SEED)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def class_distribution() -> pd.DataFrame:
    train, test = load_split()
    table = pd.DataFrame({"train": train.label.value_counts(), "test": test.label.value_counts()})
    table = table.reindex(LABELS)
    table.loc["total"] = table.sum()
    return table.astype(int)


def evaluate(name: str, predict_fn: Callable[[str], str], cost_per_call: float = 0.0,
             cost_fn: Callable[[], float] | None = None, repeats: int = 5,
             warmup: bool = True) -> dict:
    """Score predict_fn on the fixed test set.

    Latency is timed per message. `warmup` makes one untimed call first so that
    lazy initialisation is excluded. `repeats` passes are timed; predictions come
    from the first. `cost_fn` returns cumulative measured USD (from API usage)
    and takes precedence over `cost_per_call`. A call that raises counts as wrong.
    """
    _, test = load_split()
    if warmup:
        predict_fn("warm up call")
    spent_before = cost_fn() if cost_fn else 0.0
    preds, times, errors = [], [], 0
    for run in range(repeats):
        for text in test.text:
            start = time.perf_counter()
            try:
                label = predict_fn(text)
            except Exception as exc:  # reported, never hidden
                label, errors = ERROR, errors + 1
                print(f"  [{name}] prediction failed: {type(exc).__name__}")
            times.append((time.perf_counter() - start) * 1000)
            if run == 0:
                preds.append(label)
    if cost_fn:
        usd_per_1k = (cost_fn() - spent_before) / len(times) * 1000
    else:
        usd_per_1k = cost_per_call * 1000
    matrix = confusion_matrix(test.label, preds, labels=LABELS + ([ERROR] if ERROR in preds else []))
    result = {
        "model": name,
        "accuracy": round(float(accuracy_score(test.label, preds)), 4),
        "macro_f1": round(float(f1_score(test.label, preds, labels=LABELS, average="macro",
                                         zero_division=0)), 4),
        "ms_per_item": round(float(np.mean(times)), 4),
        "p95_ms": round(float(np.percentile(times, 95)), 4),
        "usd_per_1k": round(float(usd_per_1k), 6),
        "errors": errors,
        "n_test": len(test),
        "confusion_matrix": matrix.tolist(),
    }
    test.assign(predicted=preds).to_csv(RESULTS / f"predictions_{name}.csv", index=False)
    print(json.dumps({k: v for k, v in result.items() if k != "confusion_matrix"}))
    print(matrix)
    return result


if __name__ == "__main__":
    print(class_distribution())
