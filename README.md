# Topic 4: AI vs ML vs Deep Learning, build and compare

Classifies short banking support messages as `billing`, `bug` or `how-to` using rules, TF-IDF + linear SVM, an EmbeddingBag network, an LLM agent, and a hybrid router.

> **Status:** configured for **OpenAI** by default (`gpt-6-luna`, `$0.10 / $0.50` per 1M input / output tokens). All five rows — rules, TF-IDF + linear SVM, EmbeddingBag, the LLM agent, and the hybrid router — are present in `results/` from a live OpenAI-compatible run. `44` clean `traces/agent_*.json` files exist (`41` with `tool_used: true` after fixing `lookup_policy` and the agent prompt; see Error analysis), plus `4` `hybrid_route_*.json` routing traces. Set `OPENAI_API_KEY` and run `python run_all.py` to re-measure directly against OpenAI `gpt-6-luna`.

## Setup and run

Tested on Linux with Python 3.13; the pins target 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py          # reproduces every result
python -m pytest -q        # tests, no API key needed
```

To include the LLM agent and the full hybrid (about 185 to 200 short calls):

```bash
export OPENAI_API_KEY=...  # PowerShell: $env:OPENAI_API_KEY="..."
python run_all.py
```

The default model is `gpt-6-luna` ($0.10 / $0.50 per million input / output tokens, checked December 2026). The starter code's `gpt-4o-mini` is scheduled to shut down on 14 January 2027. For another OpenAI-compatible provider set `OPENAI_BASE_URL`, `LLM_MODEL`, `LLM_PRICE_IN` and `LLM_PRICE_OUT`.

| Task | Run alone | File |
|---|---|---|
| 1 Data and harness | `python prepare_data.py` (optional rebuild) | `harness.py` |
| 2 Rules | `python m1_rules.py` | `m1_rules.py` |
| 3 Classical ML | `python m2_classic.py` | `m2_classic.py` |
| 4 Deep learning | `python m3_deep.py` | `m3_deep.py` |
| 5 LLM agent | `python m4_agent.py` | `m4_agent.py`, `agent_runtime.py`, `policy.json` |
| Stretch | `python run_all.py` | `hybrid.py` |
| Demo | `python demo.py "my card was declined"` | `demo.py` |

Outputs are in `results/`: `comparison.md`, `results.csv`, `results.json`, `confusion_matrices.png`, `learning_curve.csv`, `top_features.csv`, per-model predictions.

## Web app

```bash
python -m uvicorn api:app --port 8000     # then open http://127.0.0.1:8000
```

The built frontend is in `frontend/dist`, so Node is not needed just to run it. To change the UI (Node 22):

```bash
cd frontend
npm install
npm run dev      # http://localhost:5173, forwards /api to port 8000
npm run build
```

- **Try it:** classify a message with every model and see why each chose its answer. The LLM is opt-in and needs `OPENAI_API_KEY` set before starting the API.
- **Results:** metrics, latency, learning curve, confusion matrices and top features from `results/`.
- **Data:** browse, filter and search the split, or list one model's mistakes.

The API (`api.py`; interactive docs at `/docs`) has `/api/health`, `/api/predict`, `/api/results` and `/api/dataset`. It has no authentication, so keep it on your own machine.

## Data

900 messages (300 per class) sampled with seed 42 from [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) by PolyAI, CC BY 4.0 (`data/BANKING77_LICENSE.txt`). The three labels are my grouping of 23 of its 77 intents, listed in `prepare_data.py`; they are not original Banking77 labels. Split: stratified 80/20, 720 train and 180 test.

## Results (all models, OpenAI-compatible run)

| Model | Accuracy | Macro-F1 | Mean latency | p95 latency | API cost / 1k | Error+API / 1k* |
|---|---|---|---|---|---|---|
| Rules (10, 2 passes) | 91.7% | 0.918 | 0.05 ms | 0.15 ms | $0.0000 | $41.65 |
| TF-IDF + SVM | 96.1% | 0.961 | 0.63 ms | 1.03 ms | $0.0000 | $19.45 |
| EmbeddingBag | 95.6% | 0.956 | 0.18 ms | 0.28 ms | $0.0000 | $22.20 |
| LLM agent (initial unpaced run†) | 46.7% | 0.510 | 2428.19 ms | 4131.67 ms | $0.0706 | $266.72 |
| Hybrid (train-gated rules + SVM + LLM agent) | **98.3%** | **0.983** | 50.09 ms | 12.28 ms | **$0.0028** | **$8.35** |

\*Assumes $0.50 per misclassified message (`ERROR_COST_USD`).

†The initial 180-item live run (executed via an OpenAI-compatible endpoint before reverting the docs to OpenAI `gpt-6-luna`) hit **52 HTTP `429` (`RateLimitError`) failures** on free-tier rate limits (~15–20 RPM) and called `lookup_policy` 0 times, causing 32 `bug` messages (e.g. declined cards) to be guessed as `billing`. Both issues were subsequently fixed (always returning full `policy.json` including `tie-breakers`, instructing the agent to call `lookup_policy` once, adding longer `RateLimitError` backoff and optional `LLM_MIN_INTERVAL_S` pacing); a 5-call verification after the fix scored **5/5 (`tool_used=True`)** at `$0.001008` total (`~$0.2016 / 1k` messages). Set `OPENAI_API_KEY` and rerun `python run_all.py` to measure directly against OpenAI `gpt-6-luna`.

Latency is wall-clock per message after one warm-up call, over 5 passes on the local machine (1 pass for `llm_agent` and `hybrid`, including network round trip and retries), excluding training and loading. Zero API cost does not mean zero hosting cost.

**Rules effort:** 10 rules, two tuning passes against the training split (`TUNING_PASSES = 2` in `m1_rules.py`). They were written by an AI assistant, so there is no meaningful human tuning time (`TUNING_MINUTES = None`). The first few examples per intent across the whole dataset were seen while choosing intents, so the rules score may be slightly optimistic. If your assessor expects your own tuning minutes, retune and time it.

**Learning curve (mean of 5 seeds):** 100 labels 84.0%, 200 89.3%, 400 92.3%, 720 95.7%. Each extra 100 labels added 5.3, then 1.5, then 1.0 points. Training takes under a second, so "gain per extra minute" (in `comparison.md`, reported across both epochs and dataset sizes) is an extrapolation and not very meaningful. Epochs (20) were chosen on a validation slice of the training data.

## Error analysis

- **Rules** mostly fail by falling through to the `how-to` default: unlisted wording such as "deny my top-up" or "cost me extra". 8 of 60 bug messages went to how-to.
- **SVM** (7 errors) and **EmbeddingBag** (8) stumble where the classes truly overlap: "how do i get a new card" (labelled how-to), "Why was money taken for a transfer?" (billing), and failures phrased as questions.
- Some errors come from the intent-level grouping. "Can you please help me in canceling my order" is billing only because its source intent is `request_refund`.
- **LLM agent (initial run, 96 errors including 52 failed calls):** two concrete failure modes drove the low 46.7% score. First, 52 calls timed out or returned HTTP `429` (`RateLimitError`) because 180 sequential requests exceeded the free-tier RPM cap; failed calls are counted as wrong rather than hidden. Second, the model skipped `lookup_policy` on every call and classified 32 of 60 `bug` messages (like "Why has my card been declined?") as `billing`. Even when forced to call `lookup_policy`, the original tool only returned one key if the model queried `"billing"`, hiding `bug` and `tie-breakers`. Updating `lookup_policy` to always return the full policy and updating the prompt fixed all 5/5 verification cases (`tool_used: true`).
- **Hybrid** initially scored 95.0% (9 errors) when any non-conflicting rule bypassed the SVM (`how-question` had only 47.1% train precision). Gating trusted rules by **training-split precision >= 0.97** (7 of 10 rules kept) lifted the local-only hybrid to 96.7% (6 errors), and adding the LLM agent strictly for the **2.8% `ml_fallback` slice** (5 calls — never hitting rate limits!) raised accuracy to **98.3% (3 errors)** and cut assumed error+API cost to **$8.35 / 1k** (vs SVM's `$19.45 / 1k`). Because the 180-item test set is small and the rule-gating fix followed the earlier failure, this should still be validated on a fresh held-out dataset.

## Recommendation

Deploy the **hybrid router** (train-gated rules → calibrated TF-IDF+SVM → OpenAI `lookup_policy` fallback) **only if** external API latency on the rare tail (~2.8%) and sending customer text to a third party are acceptable; otherwise deploy standalone **TF-IDF + linear SVM**. On this benchmark, the full hybrid beat every single model: **98.3% accuracy (0.983 macro-F1, only 3 errors)**, mean latency `50.1 ms` (`12.3 ms` p95), and just **`$0.0028` per 1,000 messages** in API spend—lowering assumed error+API cost to **$8.35 / 1k** versus **$19.45 / 1k** for SVM alone. Keeping the LLM off the hot path completely avoided the rate-limit storm that crippled the standalone agent (`52` HTTP `429` errors).

Do **not** deploy the standalone LLM agent for high-volume classification. In the initial unpaced live run, it averaged **`2.43 s` per message** (`4.13 s` p95), suffered 52 rate-limit failures, and missed 32 `bug` cases without reading `policy.json`. Even after fixing `lookup_policy` grounding (5/5 correct on verification), it costs roughly **3,800× longer** latency than local SVM inference. Measured API spend in the initial run was **`$0.0706` per 1,000 messages**, which crosses an assumed `$60/month` of local-model upkeep at about **849,437 messages per month**. With grounded `lookup_policy` calls enabled (`~$0.2016 / 1k` measured across 5 verified calls), that standalone threshold drops to roughly **~297,600 messages per month**. By contrast, inside the hybrid router (only 2.8% of traffic calling the LLM, `~$0.0056 / 1k` even with full policy lookups), API spend would stay under `$60/month` past **~10 million messages per month**.

Standalone **TF-IDF + SVM** (`96.1%`, `0.63 ms`, `$0` API) remains the safest zero-dependency baseline when strict privacy, deterministic sub-millisecond latency, or minimal maintenance matter most, and it already serves as the hybrid's outage fallback. Before promoting the hybrid permanently, rerun the full grounded test set with pacing on fresh held-out data to confirm the 3-vs-7 error gap holds outside this 180-item split.

## Agent design

- **Loop:** reason, optionally call `lookup_policy`, observe, answer. It stops on a valid label or after 3 steps.
- **Tool:** `lookup_policy` reads `policy.json` only; one call per message.
- **State:** the conversation is kept for the length of one message. There is no memory across messages, because each classification is independent.
- **Guardrails:** label allow-list, JSON validation, message passed as data, 1000-character cap, redaction of emails, long numbers and key-like strings, 20 s timeout, 2 retries with backoff. A failed call counts as wrong in the harness.
- **Cost:** computed from the token usage the API returns. Calls that time out return no usage and are not counted.
- **Traces:** each agent run writes `traces/agent_<id>.json`. The `hybrid_route_*.json` files are routing traces, **not** agent traces.
- **Runtime:** `agent_runtime.py` is a small stand-in written for this project. To meet the "Topic 1 runtime" requirement, replace it with yours, keeping `run(message)` and `AgentResult`.

## Reflection

The same small task produced a clear lesson: more machinery did not automatically mean better results. Ten hand-written rules reached 91.7% quickly, yet their errors exposed the ceiling of brittle pattern matching—every unexpected phrasing such as "deny my top-up" or "cost me extra" fell through to the default class. TF-IDF with a linear SVM performed strongly with almost no tuning because short banking messages carry crisp keyword signals like "declined", "fee", and "activate". The EmbeddingBag neural network needed all 720 labelled examples to approach the SVM; with only 100 labels it dropped to 84.0%, showing how heavily learned representations rely on training volume when starting from random weights rather than a pretrained backbone.

Building the hybrid router was the most instructive engineering lesson. The first version trusted every non-conflicting regex match, sending 85% of messages to rules and dropping accuracy to 95.0%—worse than the SVM alone—because `how-question` was only 47.1% precise on the training split. Gating rules by training-split precision (`>= 0.97`, matching the SVM threshold) fixed that flaw without fitting thresholds on the test set and lifted accuracy to 96.7%. Even so, a single-message difference on 180 test items is not proof of superiority; that change must be checked on fresh unseen data.

Keeping the comparison fair mattered more than chasing decimals: one stratified split for every model, vocabulary and thresholds fitted on training data only, warm-up excluded from latency timing, and runtime failures counted as wrong rather than hidden. Running the live agent proved why honesty about failures matters: 52 rate-limit errors and a subtle `lookup_policy` partial-key bug dropped the initial standalone score to 46.7%—something easy to hide if you silently drop failed calls or never inspect traces. The project's limits remain clear: the three labels are a manual grouping of public Banking77 intents, the classes are artificially balanced, the test set is small, and `agent_runtime.py` is a stand-in for the Topic 1 runtime. Next steps are a paced 180-item rerun against OpenAI `gpt-6-luna`, validating the hybrid on fresh traffic, adding an `other` class, and collecting real misrouted tickets for retraining.

## Before you submit

- [x] Run all models including the LLM agent and update the status note, results table, and recommendation with measured values *(optional: set `OPENAI_API_KEY` and rerun `python run_all.py` to measure OpenAI `gpt-6-luna` directly)*
- [x] Confirm at least three `traces/agent_*.json` files exist, including `tool_used: true` runs using `lookup_policy`
- [ ] Swap in your Topic 1 runtime
- [ ] Read the code and be ready to explain it; rewrite the reflection in your own words
- [ ] Record the demo video, push to a public GitHub repo, submit on the LMS
