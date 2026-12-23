"""M2: TF-IDF (1-2 grams) + linear SVM. Fitted on the training split only."""
import time

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.svm import LinearSVC

from config import ARTIFACTS, SEED
from harness import evaluate, load_split


def build_pipeline() -> Pipeline:
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2),
                         LinearSVC(random_state=SEED))


def train_model() -> tuple[Pipeline, float]:
    train, _ = load_split()
    pipe = build_pipeline()
    start = time.perf_counter()
    pipe.fit(train.text, train.label)
    seconds = time.perf_counter() - start
    joblib.dump(pipe, ARTIFACTS / "tfidf_svm.joblib")
    return pipe, seconds


def top_features(pipe: Pipeline, n: int = 8) -> dict[str, list[str]]:
    vectorizer, clf = pipe.steps[0][1], pipe.steps[1][1]
    names = vectorizer.get_feature_names_out()
    return {str(cls): [str(names[i]) for i in row.argsort()[-n:][::-1]]
            for cls, row in zip(clf.classes_, clf.coef_)}


if __name__ == "__main__":
    model, secs = train_model()
    print(f"trained in {secs:.3f}s")
    evaluate("tfidf_svm", lambda t: str(model.predict([t])[0]))
    print(top_features(model))
