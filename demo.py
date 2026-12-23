"""Classify one message with every available model: python demo.py "my card was declined" """
import os
import sys

import m1_rules
import m2_classic
import m3_deep
from hybrid import Hybrid

if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) or "Why was I charged twice?"
    agent = None
    if os.getenv("OPENAI_API_KEY"):
        from m4_agent import AgentClassifier
        agent = AgentClassifier()
    svm, _ = m2_classic.train_model()
    deep, _ = m3_deep.train_model()
    print("message     :", text)
    print("rules       :", m1_rules.explain(text))
    print("tfidf_svm   :", svm.predict([text])[0])
    print("embeddingbag:", deep.predict(text))
    if agent:
        print("llm_agent   :", agent.agent.run(text))
    print("hybrid      :", Hybrid(agent).route(text))
