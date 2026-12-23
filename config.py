"""Shared constants. Every script reads the seed and labels from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
ARTIFACTS = ROOT / "artifacts"
TRACES = ROOT / "traces"
SEED = 42
LABELS = ["billing", "bug", "how-to"]
for _d in (RESULTS, ARTIFACTS, TRACES):
    _d.mkdir(exist_ok=True)
