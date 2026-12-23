"""Hybrid router: train-verified confident rules -> calibrated TF-IDF+SVM -> LLM agent.

Both the trusted rule set and the ML threshold are chosen from the training split only
using TARGET_PRECISION.
"""
import json
import os
from collections import defaultdict

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_predict

import m1_rules
from config import TRACES
from harness import load_split
from m2_classic import build_pipeline

TARGET_PRECISION = float(os.getenv("HYBRID_TARGET_PRECISION", "0.97"))


class Hybrid:
    def __init__(self, agent=None, threshold: float | None = None):
        train, _ = load_split()
        self.rule_train_precision, self.trusted_rules = self._pick_trusted_rules(train)
        model = CalibratedClassifierCV(build_pipeline(), method="sigmoid", cv=5)
        self.threshold = threshold if threshold is not None else self._pick_threshold(model, train)
        self.model = model.fit(train.text, train.label)
        self.agent = agent
        self.reset()

    @staticmethod
    def _pick_trusted_rules(train) -> tuple[dict[str, float], set[str]]:
        counts = defaultdict(lambda: [0, 0])
        for text, label in zip(train.text, train.label):
            rule = m1_rules.explain(text)
            if rule["confident"]:
                counts[rule["rule"]][1] += 1
                if rule["label"] == label:
                    counts[rule["rule"]][0] += 1
        precision = {name: round(ok / total, 4) for name, (ok, total) in sorted(counts.items()) if total}
        trusted = {name for name, (ok, total) in counts.items() if total and ok / total >= TARGET_PRECISION}
        return precision, trusted

    @staticmethod
    def _pick_threshold(model, train) -> float:
        probs = cross_val_predict(model, train.text, train.label, cv=5, method="predict_proba")
        classes = np.unique(train.label)
        correct = classes[probs.argmax(1)] == train.label.to_numpy()
        confidence = probs.max(1)
        for t in np.arange(0.40, 0.991, 0.01):
            accepted = confidence >= t
            if accepted.any() and correct[accepted].mean() >= TARGET_PRECISION:
                return round(float(t), 2)
        return 0.99

    def reset(self) -> None:
        self.routes = {"rules": 0, "ml": 0, "agent": 0, "ml_fallback": 0}
        self.example_traces: dict[str, dict] = {}

    def route(self, text: str) -> dict:
        rule = m1_rules.explain(text)
        if rule["confident"] and rule["rule"] in self.trusted_rules:
            return {"label": rule["label"], "stage": "rules", "rule": rule["rule"]}
        probs = self.model.predict_proba([text])[0]
        best = int(probs.argmax())
        out = {"label": str(self.model.classes_[best]), "ml_confidence": round(float(probs[best]), 4)}
        if probs[best] >= self.threshold:
            return {**out, "stage": "ml"}
        if self.agent:
            try:
                return {**out, "label": self.agent.predict(text), "stage": "agent"}
            except Exception as exc:  # degrade to the ML answer
                out["agent_error"] = type(exc).__name__
        return {**out, "stage": "ml_fallback"}

    def predict(self, text: str) -> str:
        decision = self.route(text)
        stage = decision["stage"]
        self.routes[stage] += 1
        if stage not in self.example_traces:
            self.example_traces[stage] = {"input_message": text, "threshold": self.threshold,
                                          "llm_available": bool(self.agent), **decision}
        return decision["label"]

    def save_example_traces(self) -> None:
        """Write one recorded routing trace per observed stage without extra model calls."""
        for stage, record in self.example_traces.items():
            (TRACES / f"hybrid_route_{stage}.json").write_text(json.dumps(record, indent=2))
