from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

BUNDLE_DIR = Path(
    "/home/bioarmbox/stuff/cellgemma-decoders-work/prepared/norman/both_genes_unseen"
)
MODEL_DIR = Path("/home/bioarmbox/models/cellgemma/weights")
REPRO_DIR = Path("/home/bioarmbox/stuff/cellgemma-reproduction")
GENERATIONS_DIR = Path(
    "/home/bioarmbox/stuff/cellgemma-decoders-work/stack/generations/norman_both_genes_unseen"
)
