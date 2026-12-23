"""HTTP API over the classifiers, and host for the built frontend.

    python -m uvicorn api:app --port 8000
Local use only: there is no authentication.
"""
import copy
import json
import os
import time
from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

import m1_rules
import m2_classic
import m3_deep
from config import LABELS, RESULTS, ROOT
from harness import load_split
from hybrid import Hybrid

models: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    models["svm"], _ = m2_classic.train_model()
    models["deep"], _ = m3_deep.train_model()
    models["hybrid"] = Hybrid()
    if os.getenv("OPENAI_API_KEY"):
        from m4_agent import AgentClassifier
        models["agent"] = AgentClassifier()
    yield
    models.clear()


app = FastAPI(title="Support message classifier", lifespan=lifespan)


class PredictRequest(BaseModel):
    text: str = Field(max_length=1000)
    use_llm: bool = False  # off by default because each LLM call costs money

    @field_validator("text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message is empty")
        return value.strip()


def timed(fn):
    start = time.perf_counter()
    out = fn()
    return out, round((time.perf_counter() - start) * 1000, 3)


def svm_terms(text: str, label: str, n: int = 5) -> list[dict]:
    """Words in this message that pushed the SVM towards its chosen class."""
    vectorizer, clf = models["svm"].steps[0][1], models["svm"].steps[1][1]
    row = vectorizer.transform([text]).toarray()[0]
    weights = row * clf.coef_[list(clf.classes_).index(label)]
    names = vectorizer.get_feature_names_out()
    return [{"term": str(names[i]), "weight": round(float(weights[i]), 3)}
            for i in weights.argsort()[::-1][:n] if weights[i] > 0]


@app.get("/api/health")
def health():
    return {"status": "ok", "llm_available": "agent" in models, "labels": LABELS}


@app.post("/api/predict")
def predict(request: PredictRequest):
    text, agent = request.text, models.get("agent") if request.use_llm else None
    if request.use_llm and not agent:
        raise HTTPException(400, "LLM is not configured. Set OPENAI_API_KEY and restart the API.")
    rule, ms_rules = timed(lambda: m1_rules.explain(text))
    svm, ms_svm = timed(lambda: str(models["svm"].predict([text])[0]))
    deep, ms_deep = timed(lambda: models["deep"].predict(text))
    out = [
        {"model": "rules", "label": rule["label"], "ms": ms_rules, "usd": 0, "rule": rule["rule"]},
        {"model": "tfidf_svm", "label": svm, "ms": ms_svm, "usd": 0, "terms": svm_terms(text, svm)},
        {"model": "embeddingbag", "label": deep, "ms": ms_deep, "usd": 0},
    ]
    answer = None
    if agent:
        from m4_agent import PRICE_IN, PRICE_OUT
        try:
            answer, ms = timed(lambda: agent.agent.run(text))
            out.append({"model": "llm_agent", "label": answer.label, "ms": ms,
                        "usd": (answer.input_tokens * PRICE_IN + answer.output_tokens * PRICE_OUT) / 1e6,
                        "reason": answer.reasoning_summary, "confidence": answer.confidence,
                        "tool_used": answer.tool_used})
        except Exception as exc:  # show the failure; never leak provider details
            out.append({"model": "llm_agent", "label": None, "error": type(exc).__name__})

    router = copy.copy(models["hybrid"])
    if answer:  # reuse the answer above so one request never pays for the LLM twice
        router.agent = type("Cached", (), {"predict": staticmethod(lambda _: answer.label)})()
    decision, ms = timed(lambda: router.route(text))
    usd = 0
    if decision["stage"] == "agent":
        llm = next(p for p in out if p["model"] == "llm_agent")
        ms, usd = round(ms + llm["ms"], 3), llm["usd"]
    out.append({"model": "hybrid", "ms": ms, "usd": usd, **decision})
    return {"predictions": out}


def read_results() -> dict:
    path = RESULTS / "results.json"
    if not path.exists():
        raise HTTPException(404, "No results yet. Run: python run_all.py")
    return json.loads(path.read_text())


@app.get("/api/results")
def results():
    data = read_results()
    curve = pd.read_csv(RESULTS / "learning_curve.csv")
    data["learning_curve"] = curve[["labels", "accuracy_mean", "accuracy_std"]].to_dict("records")
    data["top_features"] = pd.read_csv(RESULTS / "top_features.csv").to_dict("list")
    return data


@app.get("/api/dataset")
def dataset(split: Literal["train", "test"] = "test", label: str = "", q: str = "",
            errors_of: Literal["", "rules", "tfidf_svm", "embeddingbag", "llm_agent",
                               "hybrid", "hybrid_no_llm"] = "",
            page: int = Query(1, ge=1)):
    train, test = load_split()
    frame = train if split == "train" else test
    if errors_of:
        path = RESULTS / f"predictions_{errors_of}.csv"
        if split != "test" or not path.exists():
            raise HTTPException(404, "No predictions for that model and split.")
        frame = pd.read_csv(path)
        frame = frame[frame.label != frame.predicted]
    if label:
        frame = frame[frame.label == label]
    if q:
        frame = frame[frame.text.str.contains(q, case=False, regex=False)]
    size = 15
    return {"total": len(frame), "page_size": size,
            "rows": frame.iloc[(page - 1) * size: page * size].to_dict("records")}


class SinglePageApp(StaticFiles):
    """Serve index.html for client-side routes such as /results."""

    async def get_response(self, path, scope):
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code == 404 and not path.startswith("api") and "." not in path:
                return await super().get_response("index.html", scope)
            raise


DIST = ROOT / "frontend" / "dist"
if DIST.exists():
    app.mount("/", SinglePageApp(directory=DIST, html=True), name="frontend")
