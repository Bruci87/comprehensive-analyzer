"""Caminhos e constantes do sistema."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("CBIR_ROOT", Path(__file__).resolve().parent.parent))

DATA_DIR = ROOT / "data"
COLLECTION_DIR = DATA_DIR / "collection"
THUMBS_DIR = DATA_DIR / "thumbs"
INDEX_DIR = DATA_DIR / "index"
DB_PATH = INDEX_DIR / "metadata.db"
METRICS_CSV = DATA_DIR / "metrics.csv"

CLIENT_DIR = ROOT / "client"

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
THUMB_MAX_SIDE = 160

APPROACHES = ("traditional", "deep")
DEFAULT_INDEX_TYPE = "IndexFlatIP"


def index_path(approach: str) -> Path:
    return INDEX_DIR / f"{approach}.faiss"


def scaler_path(approach: str) -> Path:
    """Parâmetros de normalização: artefato do índice, não do extrator (RN07)."""
    return INDEX_DIR / f"{approach}.scaler.json"


def blocks_path(approach: str) -> Path:
    return INDEX_DIR / f"{approach}.blocks.json"


def ensure_dirs() -> None:
    for d in (DATA_DIR, COLLECTION_DIR, THUMBS_DIR, INDEX_DIR):
        d.mkdir(parents=True, exist_ok=True)
