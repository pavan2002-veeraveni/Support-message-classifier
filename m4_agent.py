"""M4: LLM agent classifier with a lookup_policy tool and measured token cost.

Environment: OPENAI_API_KEY (required), LLM_MODEL, LLM_PRICE_IN, LLM_PRICE_OUT
(USD per million tokens), LLM_REASONING_EFFORT, OPENAI_BASE_URL (compatible APIs).
"""
import json
import os
import time

from agent_runtime import Agent
from config import LABELS, ROOT, TRACES
from harness import evaluate

MODEL = os.getenv("LLM_MODEL", "gpt-6-luna")
PRICE_IN = float(os.getenv("LLM_PRICE_IN", "0.10"))
PRICE_OUT = float(os.getenv("LLM_PRICE_OUT", "0.50"))
MIN_INTERVAL_S = float(os.getenv("LLM_MIN_INTERVAL_S", "0"))
DEFAULT_EFFORT = "" if (os.getenv("OPENAI_BASE_URL") or MODEL.startswith("gpt-4")) else "none"
EFFORT = os.getenv("LLM_REASONING_EFFORT", DEFAULT_EFFORT)
POLICY = json.loads((ROOT / "policy.json").read_text())


def lookup_policy(query: str) -> str:
    """Deterministic lookup in the local policy file. Always includes tie-breakers."""
    return json.dumps(POLICY)


def openai_llm():
    from openai import OpenAI

    client = OpenAI(timeout=20.0, max_retries=0)  # retries are handled by the agent
    extra = {"reasoning_effort": EFFORT} if EFFORT else {}
    last_call = [0.0]

    def call(messages):
        if MIN_INTERVAL_S > 0:
            wait = MIN_INTERVAL_S - (time.monotonic() - last_call[0])
            if wait > 0:
                time.sleep(wait)
        last_call[0] = time.monotonic()
        response = client.chat.completions.create(
            model=MODEL, messages=messages, temperature=0,
            response_format={"type": "json_object"}, **extra)
        if response.usage is None:
            raise RuntimeError("provider returned no token usage; cost cannot be measured")
        return (response.choices[0].message.content or "",
                response.usage.prompt_tokens, response.usage.completion_tokens)

    return call


class AgentClassifier:
    def __init__(self, llm=None, trace_dir=TRACES):
        self.tokens_in = self.tokens_out = self.calls = self.tool_runs = 0
        self.agent = Agent(llm or openai_llm(), LABELS, {"lookup_policy": lookup_policy},
                           trace_dir=trace_dir)
        self.agent.on_usage = self._add_usage

    def _add_usage(self, tokens_in: int, tokens_out: int) -> None:
        self.tokens_in += tokens_in
        self.tokens_out += tokens_out

    def spend(self) -> float:
        return (self.tokens_in * PRICE_IN + self.tokens_out * PRICE_OUT) / 1e6

    def predict(self, text: str) -> str:
        result = self.agent.run(text)
        self.calls += 1
        self.tool_runs += result.tool_used
        return result.label


if __name__ == "__main__":
    clf = AgentClassifier()
    print(evaluate("llm_agent", clf.predict, cost_fn=clf.spend, repeats=1))
    print(f"tokens in={clf.tokens_in} out={clf.tokens_out} tool runs={clf.tool_runs}/{clf.calls}")
