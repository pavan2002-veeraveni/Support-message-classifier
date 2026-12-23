"""M1: hand-written keyword and regex rules, tuned on the training split only.

Rules run in priority order; the first match wins. `explain` reports which fired.
"""
import re

from harness import evaluate

FALLBACK = "how-to"  # classes are balanced, so this is a choice, not a majority class
TUNING_PASSES = 2
TUNING_MINUTES: float | None = None  # AI-assisted; set measured minutes if you retune manually

_SOURCE = [
    # (name, label, pattern)
    ("refund", "billing", r"\brefund|\bmoney back|cancel (a|my|this) (purchase|transaction)|(need|want) my purchase cancel"),
    ("duplicate", "billing", r"\b(twice|double|duplicate[ds]?|two of the same|two charges|multiple times|repeat(ed)?|more th[ae]n (one|once))\b"),
    ("something-broken", "bug", r"\b(declin\w*|reject\w*|refused|fail\w*|non-?functional)\b"),
    ("negation-failure", "bug", r"\b(not|isn'?t|won'?t|wouldn'?t|doesn'?t|didn'?t|hasn'?t|wasn'?t|don'?t think)\b.{0,30}\b(work\w*|go(ne)? through|complet\w*|accept\w*|successful|let me)"),
    ("cannot-do", "bug", r"\b(can'?t|cannot|couldn'?t|unable|not able|won'?t let)\b.{0,30}\b(use|transfer|top|add|get|withdraw|pay|make|complete)"),
    ("charges", "billing", r"\b(charge[ds]?|charging|fees?|overcharged|statement)\b|[£$€]\s?\d|\d\s?[£$€]"),
    ("card-setup", "how-to", r"\b(activat\w*|pin|virtual card|physical card|disposable|order|new card|real card|actual card)\b"),
    ("account-admin", "how-to", r"\b(verif\w*|identi\w*|terminat\w*|delet\w*|close|change|edit|update)\b"),
    ("how-question", "how-to", r"\b(how (do|can|would|to)|where (do|can)|can i|may i|is there a way)\b"),
    ("problem-words", "bug", r"\b(wrong|broken|problems?|issue|error|quit working|trouble|unsuccessful\w*)\b"),
]
RULES = [(name, label, re.compile(pattern, re.I)) for name, label, pattern in _SOURCE]


def explain(text: str) -> dict:
    text = text.replace("\u2019", "'")
    matches = [(name, label) for name, label, pattern in RULES if pattern.search(text)]
    if not matches:
        return {"label": FALLBACK, "rule": None, "confident": False}
    # "Confident" = every rule that fired agrees on the class.
    return {"label": matches[0][1], "rule": matches[0][0],
            "confident": len({label for _, label in matches}) == 1}


def predict(text: str) -> str:
    return explain(text)["label"]


if __name__ == "__main__":
    mins = f"{TUNING_MINUTES:.1f} min" if TUNING_MINUTES is not None else "n/a (AI-assisted)"
    print(f"{len(RULES)} rules, {TUNING_PASSES} tuning passes, tuning time: {mins}")
    evaluate("rules", predict)
