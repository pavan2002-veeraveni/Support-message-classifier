import pytest
from fastapi.testclient import TestClient

from api import app


@pytest.fixture(scope="module")
def client():
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("OPENAI_API_KEY", raising=False)  # tests must never spend money
        with TestClient(app) as test_client:
            yield test_client


def test_predict(client):
    predictions = client.post("/api/predict", json={"text": "I want a refund"}).json()["predictions"]
    assert [p["model"] for p in predictions] == ["rules", "tfidf_svm", "embeddingbag", "hybrid"]
    assert predictions[0]["label"] == "billing"


def test_predict_rejects_bad_input(client):
    assert client.post("/api/predict", json={"text": "   "}).status_code == 422
    assert client.post("/api/predict", json={"text": "x" * 1001}).status_code == 422
    assert client.post("/api/predict", json={"text": "hi", "use_llm": True}).status_code == 400


def test_dataset_and_results(client):
    assert client.get("/api/dataset").json()["total"] == 180
    assert client.get("/api/dataset?errors_of=tfidf_svm").json()["total"] == 7
    assert client.get("/api/dataset?errors_of=../x").status_code == 422
    assert client.get("/api/results").json()["results"]
