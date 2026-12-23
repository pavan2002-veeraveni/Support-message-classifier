"""Shared constants. Every script reads the seed and labels from here."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
IS_VERCEL = bool(os.getenv("VERCEL"))
ARTIFACTS = Path("/tmp/artifacts") if IS_VERCEL else ROOT / "artifacts"
TRACES = Path("/tmp/traces") if IS_VERCEL else ROOT / "traces"
SEED = 42
LABELS = ["billing", "bug", "how-to"]
for _d in ((ARTIFACTS, TRACES) if IS_VERCEL else (RESULTS, ARTIFACTS, TRACES)):
    _d.mkdir(parents=True, exist_ok=True)
