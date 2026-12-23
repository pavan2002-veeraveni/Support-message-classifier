"""Turn results/results.json into the comparison table and confusion-matrix figure."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import LABELS, RESULTS

UPKEEP_USD = float(os.getenv("MONTHLY_UPKEEP_USD", "60"))  # assumption: 2 h x $30
ERROR_USD = float(os.getenv("ERROR_COST_USD", "0.50"))     # assumption: one misrouted ticket
QUALITATIVE = {
    "rules": ("Exact rule that fired", "High: edit regexes as wording changes"),
    "tfidf_svm": ("Top weighted n-grams per class", "Low: relabel and retrain"),
    "embeddingbag": ("Weak: opaque embeddings", "Medium: retrain, tune, PyTorch dependency"),
    "llm_agent": ("Stated reason and tool trace (not proof of internals)",
                  "Medium: prompts, model retirements, price changes"),
    "hybrid": ("Stage recorded per message", "High: three systems to maintain"),
    "hybrid_no_llm": ("Stage recorded per message", "Medium: rules and model"),
}


def plot_confusions(results: list[dict]) -> None:
    cols = 3
    rows = -(-len(results) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.8 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, result in zip(axes.flat, results):
        matrix = result["confusion_matrix"]
        names = LABELS + (["error"] if len(matrix) > len(LABELS) else [])
        ax.axis("on")
        ax.imshow(matrix, cmap="Blues")
        ax.set_title(f"{result['model']}  (F1 {result['macro_f1']:.3f})")
        ax.set_xticks(range(len(names)), names)
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        peak = max(map(max, matrix))
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                ax.text(j, i, value, ha="center", va="center",
                        color="white" if value > peak / 2 else "black")
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrices.png", dpi=130)
    plt.close(fig)


def confusion_markdown(results: list[dict]) -> str:
    blocks = ["## Confusion matrices", ""]
    for r in results:
        matrix = r["confusion_matrix"]
        names = LABELS + (["error"] if len(matrix) > len(LABELS) else [])
        blocks.append(f"### {r['model']} (macro-F1 {r['macro_f1']:.4f})")
        blocks.append("")
        blocks.append("| actual \\ predicted | " + " | ".join(names) + " |")
        blocks.append("|---|" + "---|" * len(names))
        for actual, row in zip(names, matrix):
            blocks.append(f"| {actual} | " + " | ".join(map(str, row)) + " |")
        blocks.append("")
    return "\n".join(blocks).rstrip()


def write_report(results: list[dict], extra: str) -> None:
    lines = ["# Model comparison", "",
             "| Model | Accuracy | Macro-F1 | Mean ms | p95 ms | API USD/1k | Error+API USD/1k | Explainability | Maintenance |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        why, upkeep = QUALITATIVE[r["model"]]
        total = (1 - r["accuracy"]) * 1000 * ERROR_USD + r["usd_per_1k"]
        lines.append(f"| {r['model']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['ms_per_item']:.3f} "
                     f"| {r['p95_ms']:.3f} | {r['usd_per_1k']:.4f} | {total:.2f} | {why} | {upkeep} |")
    lines += ["", f"Error+API cost assumes ${ERROR_USD:.2f} per misclassified message (an assumption; "
              "set ERROR_COST_USD). Local models have zero API fee, not zero hosting cost.", ""]
    agent = next((r for r in results if r["model"] == "llm_agent"), None)
    if agent and agent["usd_per_1k"] > 0:
        volume = UPKEEP_USD / agent["usd_per_1k"] * 1000
        lines += [f"**Volume threshold:** LLM API spend passes ${UPKEEP_USD:.0f}/month of local-model upkeep "
                  f"at about {volume:,.0f} messages/month (measured price per call; upkeep is an assumption)."]
    else:
        lines += ["**LLM agent: not run.** Set OPENAI_API_KEY and run `python run_all.py` to measure it "
                  "and compute the volume threshold."]
    (RESULTS / "comparison.md").write_text(
        "\n".join(lines) + "\n\n" + confusion_markdown(results) + "\n\n" + extra,
        encoding="utf-8",
    )
    plot_confusions(results)
