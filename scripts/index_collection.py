"""Ingestão em lote da coleção.

Indexar milhares de imagens uma a uma por HTTP acrescentaria um custo de rede
irrelevante ao problema e mediria a coisa errada. Esta CLI escreve direto nos
índices e no banco, mas pelo **mesmo** `IngestService` que a API usa: o caminho
entre a imagem e o vetor indexado continua sendo um só.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np

from server import config
from server.context import Context
from server.extractors.base import fit_scaler, identity_scaler, save_blocks, save_scaler
from server.ingest import decode_image

SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def collect_paths(src: Path, limit: int | None, seed: int) -> list[Path]:
    """Caminhos ordenados e, com `limit`, subamostrados de forma determinística."""
    paths = sorted(p for p in Path(src).rglob("*") if p.suffix.lower() in SUFFIXES)
    if limit is not None and limit < len(paths):
        paths = sorted(random.Random(seed).sample(paths, limit))
    return paths


def _fit_scalers(ctx: Context, paths: list[Path]) -> None:
    """Primeira passagem: ajusta os parâmetros de normalização sobre os vetores brutos.

    Os parâmetros são artefato do índice, não do extrator: a consulta precisa usar
    exatamente os mesmos, ou o sistema degrada em silêncio (RN07).
    """
    # Um extrator cujo espaco ja e homogeneo (o embedding do DINOv2) nao recebe
    # z-score: branquea-lo com estatisticas da colecao tornaria o indice
    # dependente dela e deixaria de ser cosseno sobre o token CLS.
    wanted = [n for n, e in ctx.extractors.items() if getattr(e, "needs_scaler", True)]
    raw: dict[str, list[np.ndarray]] = {name: [] for name in wanted}
    for path in paths:
        try:
            image = decode_image(path.read_bytes())
        except ValueError:
            continue
        for name in wanted:
            raw[name].append(ctx.ingest.raw_features(image, name))

    for name, extractor in ctx.extractors.items():
        if name not in raw or not raw[name]:
            # Persiste o scaler identidade mesmo assim: o indice registra a
            # normalizacao que usou, e a consulta carrega exatamente a mesma.
            scaler = identity_scaler(extractor.dim, list(extractor.blocks))
            save_scaler(scaler, ctx.index_dir / f"{name}.scaler.json")
            save_blocks(list(extractor.blocks), ctx.index_dir / f"{name}.blocks.json")
            ctx.scalers[name] = scaler
            ctx.ingest.scalers[name] = scaler
            continue
        scaler = fit_scaler(np.vstack(raw[name]), list(extractor.blocks))
        save_scaler(scaler, ctx.index_dir / f"{name}.scaler.json")
        save_blocks(list(extractor.blocks), ctx.index_dir / f"{name}.blocks.json")
        ctx.scalers[name] = scaler
        ctx.ingest.scalers[name] = scaler


def index_collection(
    src: str | Path,
    root: str | Path | None = None,
    limit: int | None = None,
    seed: int = 42,
    label_from_dirname: bool = False,
    fit_scaler: bool = False,
    index_type: str | None = None,
    deep_extractor=None,
    verbose: bool = False,
) -> dict:
    src = Path(src)
    ctx = Context(
        Path(root) if root else config.ROOT,
        deep_extractor=deep_extractor,
        index_type=index_type,
    )
    paths = collect_paths(src, limit, seed)

    if fit_scaler:
        # Reajustar a normalização invalida qualquer vetor já indexado, portanto a
        # opção implica reconstrução completa. Apagar só os índices não basta: as
        # linhas do SQLite sobrevivem, a deduplicação por sha256 bloqueia toda
        # reindexação, e o resultado é banco cheio com índices vazios — consultas
        # devolvendo 200 com lista vazia, sem erro em lugar nenhum.
        for index in ctx.indices.values():
            index.reset()
            index.n_hint = len(paths)
        ctx.repo.clear_images()
        _fit_scalers(ctx, paths)
    else:
        for index in ctx.indices.values():
            index.n_hint = max(index.n_hint, len(paths))

    ingested, skipped, sha256s, ids = 0, 0, [], []
    for path in paths:
        label = path.parent.name if label_from_dirname else None
        filename = f"{path.parent.name}/{path.name}" if label_from_dirname else path.name
        try:
            out = ctx.ingest.ingest_bytes(path.read_bytes(), filename, label)
        except (ValueError, OSError) as exc:
            skipped += 1
            if verbose:
                print(f"ignorado: {path} ({exc})")
            continue
        if out["created"]:
            ingested += 1
            sha256s.append(out["sha256"])
            ids.append(out["id"])

    ctx.ingest.save_indices()
    ctx.refresh_staleness()
    return {
        "ingested": ingested, "skipped": skipped, "sha256s": sha256s, "ids": ids,
        "ctx": ctx, "repo": ctx.repo,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, type=Path, help="diretório com as imagens")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None, help="subamostra N imagens")
    parser.add_argument("--seed", type=int, default=42, help="semente da subamostragem")
    parser.add_argument("--label-from-dirname", action="store_true",
                        help="usa o nome do diretório como rótulo de relevância")
    parser.add_argument("--fit-scaler", action="store_true",
                        help="reajusta a normalização e reconstrói os índices")
    parser.add_argument("--index-type", default=None, choices=[None, "IndexFlatIP",
                                                               "IndexIVFFlat", "IndexHNSWFlat"])
    args = parser.parse_args()

    out = index_collection(
        src=args.src, root=args.root, limit=args.limit, seed=args.seed,
        label_from_dirname=args.label_from_dirname, fit_scaler=args.fit_scaler,
        index_type=args.index_type, verbose=True,
    )
    print(f"{out['ingested']} imagens indexadas, {out['skipped']} ignoradas")
    for name, index in out["ctx"].indices.items():
        print(f"  {name:12s} {index.size():6d} vetores  {index.disk_bytes() / 1e6:7.2f} MB")


if __name__ == "__main__":
    main()
