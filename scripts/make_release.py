"""Empacota os artefatos da entrega num único .zip.

A base de imagens fica de fora por exceder o limite de 15 MB do SIGAA; o link
consta no README e em `docs/base-de-imagens.md`, conforme o §4 do enunciado.
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

EXCLUDED_PREFIXES = (
    "data/collection/", "data/raw/", "data/thumbs/", "data/index/", "data/experiment/",
    ".git/", ".superpowers/", ".pytest_cache/", "docs/superpowers/", ".venv/", "venv/",
)
EXCLUDED_SUFFIXES = (".faiss", ".index", ".npy", ".pyc", ".db")
EXCLUDED_NAMES = {".gitignore"}


def _included(relative: Path, out_relative: Path | None = None) -> bool:
    text = relative.as_posix()
    # O arquivo de saida fica na raiz do repositorio quando se usa o comando
    # documentado. Sem esta linha, o zip le a si mesmo enquanto escreve e o
    # laco nunca termina.
    if out_relative is not None and relative == out_relative:
        return False
    if any(text.startswith(prefix) for prefix in EXCLUDED_PREFIXES):
        return False
    if any(text.endswith(suffix) for suffix in EXCLUDED_SUFFIXES):
        return False
    if "__pycache__" in relative.parts or relative.name in EXCLUDED_NAMES:
        return False
    return True


def make_release(out: str | Path, root: str | Path | None = None) -> Path:
    out = Path(out)
    root = Path(root) if root else Path(__file__).resolve().parent.parent
    out.parent.mkdir(parents=True, exist_ok=True)

    try:
        out_relative = out.resolve().relative_to(root.resolve())
    except ValueError:
        out_relative = None

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(root)
            if _included(relative, out_relative):
                zf.write(path, relative.as_posix())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=Path("entrega.zip"), type=Path)
    args = parser.parse_args()
    path = make_release(args.out)
    size = path.stat().st_size
    limit = 15 * 1024 * 1024
    print(f"{path} — {size / 1e6:.2f} MB "
          f"({'dentro' if size <= limit else 'ACIMA'} do limite de 15 MB do SIGAA)")


if __name__ == "__main__":
    main()