"""One command to reproduce everything: python run_all.py"""
import json
import os
import platform

import pandas as pd

import m1_rules
import m2_classic
import m3_deep
import report
from config import RESULTS
from harness import class_distribution, evaluate, load_split
from hybrid import TARGET_PRECISION, Hybrid


def markdown(frame: pd.DataFrame) -> str:
    frame = frame.astype(object).where(frame.notna(), "-")
    head = "| " + " | ".join(map(str, frame.columns)) + " |\n|" + "---|" * len(frame.columns)
    return head + "\n" + "\n".join("| " + " | ".join(map(str, row)) + " |" for row in frame.values.tolist())


def connect_agent():
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY not set: skipping the LLM agent.")
        return None
    from m4_agent import AgentClassifier
    agent = AgentClassifier()
    try:
        agent.predict("How do I change my PIN?")  # preflight: fail once, not 180 times
    except Exception as exc:
        print(f"LLM preflight failed ({type(exc).__name__}); skipping the agent.")
        return None
    return agent


def main() -> None:
    train, test = load_split()
    train.to_csv(RESULTS.parent / "data" / "train.csv", index=False)
    test.to_csv(RESULTS.parent / "data" / "test.csv", index=False)
    dist = class_distribution().reset_index(names="label")
    print(dist.to_string(index=False))

    results = [evaluate("rules", m1_rules.predict)]
    svm, svm_seconds = m2_classic.train_model()
    results.append(evaluate("tfidf_svm", lambda t: str(svm.predict([t])[0])))
    deep, log = m3_deep.train_model()
    results.append(evaluate("embeddingbag", deep.predict))

    agent = connect_agent()
    if agent:
        results.append(evaluate("llm_agent", agent.predict, cost_fn=agent.spend, repeats=1))

    hybrid = Hybrid(agent)
    name = "hybrid" if agent else "hybrid_no_llm"
    repeats = 1 if agent else 5
    # Warm up before resetting route counts so the warm-up never calls the LLM twice
    # or pollutes the routing percentages.
    hybrid.route("warm up call")
    hybrid.reset()
    result = evaluate(name, hybrid.predict, cost_fn=agent.spend if agent else None,
                      repeats=repeats, warmup=False)
    total = sum(hybrid.routes.values())
    routes = {k: round(v / total * 100, 1) for k, v in hybrid.routes.items()}
    results.append(result)
    hybrid.save_example_traces()

    curve = pd.DataFrame(m3_deep.learning_curve(log["epochs"]))
    features = m2_classic.top_features(svm)
    (RESULTS / "deep_training_log.json").write_text(json.dumps(log, indent=2))
    curve.to_csv(RESULTS / "learning_curve.csv", index=False)
    pd.DataFrame(features).to_csv(RESULTS / "top_features.csv", index=False)
    pd.DataFrame(results).drop(columns="confusion_matrix").to_csv(RESULTS / "results.csv", index=False)
    (RESULTS / "results.json").write_text(json.dumps(
        {"python": platform.python_version(), "machine": platform.machine(), "results": results,
         "hybrid": {"threshold": hybrid.threshold, "route_percent": routes,
                    "trusted_rules": sorted(hybrid.trusted_rules),
                    "rule_train_precision": hybrid.rule_train_precision},
         "rule_count": len(m1_rules.RULES),
         "rule_tuning_passes": m1_rules.TUNING_PASSES,
         "rule_tuning_minutes": m1_rules.TUNING_MINUTES,
         "svm_train_seconds": round(svm_seconds, 3)}, indent=2))

    tuning_note = (f"{m1_rules.TUNING_MINUTES:.1f} min" if m1_rules.TUNING_MINUTES is not None
                   else f"{m1_rules.TUNING_PASSES} passes (AI-assisted, no human timing)")
    extra = "\n\n".join([
        "## Class distribution\n\n" + markdown(dist),
        f"## Training cost\n\nRules: {len(m1_rules.RULES)} hand-written rules, {tuning_note}. "
        f"TF-IDF+SVM: {svm_seconds:.3f}s. "
        f"EmbeddingBag: {log['final_training_seconds']}s final fit, {log['epoch_search_seconds']}s epoch search.",
        "## Top 8 features per class (TF-IDF+SVM)\n\n" + markdown(pd.DataFrame(features)),
        "## Epoch curve (EmbeddingBag, train validation slice)\n\n" + markdown(pd.DataFrame(log["epoch_curve"])),
        "## Learning curve (EmbeddingBag, mean of 5 seeds)\n\n" + markdown(curve),
        f"## Hybrid routing\n\nML threshold {hybrid.threshold}; trusted rules (train precision >= "
        f"{TARGET_PRECISION}): {sorted(hybrid.trusted_rules)}. "
        f"Share of test messages per stage (%): {routes}. "
        + ("" if agent else "`ml_fallback` messages would have gone to the LLM."),
    ])
    report.write_report(results, extra + "\n")
    print(f"\nDone. See {RESULTS / 'comparison.md'}")


if __name__ == "__main__":
    main()
