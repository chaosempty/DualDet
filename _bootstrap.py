"""Ensure all local ICME/code subpackages (models, eval, training) are importable from any entry point."""
import json
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent
for sub in (CODE_ROOT, CODE_ROOT / "models", CODE_ROOT / "eval", CODE_ROOT / "training"):
    s = str(sub)
    if s not in sys.path:
        sys.path.insert(0, s)


def load_paths() -> dict:
    p = CODE_ROOT / "configs" / "paths.json"
    return json.loads(p.read_text(encoding="utf-8"))
