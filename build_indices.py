"""Script CLI para extração de características e construção dos índices FAISS.

Percorre a base de imagens organizada em diretórios por classe (ex.: COIL-100),
extrai os embeddings reais do DINOv2 em mini-batches e constrói os índices de
recuperação para as abordagens 'deep' e 'traditional' via ImageRetrievalEngine.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch

from retrieval_engine import ImageRetrievalEngine
from server.extractors.base import apply_scaler, fit_scaler, save_scaler
from server.extractors.baseline_deep import BaselineDeepExtractor
from server.extractors.baseline_traditional import BaselineTraditionalExtractor
from server.ingest import decode_image

ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def default_data_dir() -> Path:
    nested = ROOT / "data" / "raw" / "raw"
    if nested.is_dir():
        return nested
    return ROOT / "data" / "raw"


def _relative_or_abs(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def collect_image_items(
    data_dir: Path,
    limit: int | None = None,
    sampling: str = "stratified",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Coleta caminhos de imagens e monta os metadados com rótulo pelo nome da pasta."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Diretório da base de imagens não encontrado: {data_dir}")

    all_paths = sorted(
        p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not all_paths:
        raise ValueError(f"Nenhuma imagem encontrada em {data_dir}.")

    if limit is not None and limit < len(all_paths):
        if limit <= 0:
            raise ValueError(f"--limit deve ser positivo, recebido {limit}.")
        rng = random.Random(seed)
        if sampling == "random":
            selected_paths = sorted(rng.sample(all_paths, limit))
        elif sampling == "stratified":
            by_label: dict[str, list[Path]] = {}
            for p in all_paths:
                by_label.setdefault(p.parent.name, []).append(p)
            labels = sorted(by_label.keys())
            n_labels = len(labels)
            base_quota = limit // n_labels
            remainder = limit % n_labels
            bonus_labels = set(rng.sample(labels, remainder)) if remainder > 0 else set()

            chosen: list[Path] = []
            leftover: list[Path] = []
            for label in labels:
                group = by_label[label]
                quota = base_quota + (1 if label in bonus_labels else 0)
                if quota >= len(group):
                    chosen.extend(group)
                else:
                    picked = set(rng.sample(group, quota))
                    chosen.extend(p for p in group if p in picked)
                    leftover.extend(p for p in group if p not in picked)

            if len(chosen) < limit and leftover:
                extra = rng.sample(leftover, min(limit - len(chosen), len(leftover)))
                chosen.extend(extra)
            selected_paths = sorted(chosen)
        else:
            raise ValueError(f"Modo de amostragem inválido: {sampling!r}.")
    else:
        selected_paths = all_paths

    items: list[dict[str, Any]] = []
    for idx, path in enumerate(selected_paths):
        label = path.parent.name
        items.append(
            {
                "image_id": idx,
                "filename": f"{label}/{path.name}",
                "filepath": _relative_or_abs(path),
                "label": label,
            }
        )
    return items


def resolve_item_path(item: dict[str, Any]) -> Path:
    path = Path(item["filepath"])
    return path if path.is_absolute() else (ROOT / path)


def extract_deep_batch(
    items: list[dict[str, Any]],
    extractor: BaselineDeepExtractor,
    batch_size: int = 32,
    verbose: bool = True,
) -> np.ndarray:
    """Extrai embeddings CLS do DINOv2 em mini-batches mantendo equivalência com extract()."""
    if batch_size <= 0:
        raise ValueError(f"batch_size deve ser positivo, recebido {batch_size}.")

    chunks: list[np.ndarray] = []
    total = len(items)
    for start in range(0, total, batch_size):
        batch_items = items[start:start + batch_size]
        tensors = []
        for item in batch_items:
            img_bgr = decode_image(resolve_item_path(item).read_bytes())
            tensors.append(extractor.preprocess(img_bgr))
        pixel_values = torch.cat(tensors, dim=0)
        with torch.inference_mode():
            output = extractor.model(pixel_values=pixel_values)
            cls_batch = output.last_hidden_state[:, 0, :].cpu().numpy()
        chunks.append(np.ascontiguousarray(cls_batch, dtype=np.float32))
        if verbose and (start + len(batch_items) == total or (start // batch_size) % 5 == 0):
            print(f"  [deep] {start + len(batch_items)}/{total} imagens processadas...", flush=True)

    return np.ascontiguousarray(np.vstack(chunks), dtype=np.float32)


def generate_mock_traditional(
    n_items: int,
    dim: int = 144,
    seed: int = 42,
) -> np.ndarray:
    """Gera vetores L2-normalizados simulados para testar qualquer dimensão D."""
    if dim <= 0:
        raise ValueError(f"mock_dim deve ser positivo, recebido {dim}.")
    rng = np.random.default_rng(seed)
    mat = np.ascontiguousarray(rng.standard_normal((n_items, dim)), dtype=np.float32)
    faiss.normalize_L2(mat)
    return mat


def extract_traditional_baseline(
    items: list[dict[str, Any]],
    scaler_out: Path | None = None,
    verbose: bool = True,
) -> tuple[np.ndarray, str]:
    """Extrai descritores PDI clássicos com normalização por blocos."""
    extractor = BaselineTraditionalExtractor()
    raw_vectors: list[np.ndarray] = []
    total = len(items)
    for idx, item in enumerate(items, start=1):
        img_bgr = decode_image(resolve_item_path(item).read_bytes())
        raw_vectors.append(extractor.extract(img_bgr))
        if verbose and (idx == total or idx % 200 == 0):
            print(f"  [traditional] {idx}/{total} imagens processadas...", flush=True)

    raw_mat = np.ascontiguousarray(np.vstack(raw_vectors), dtype=np.float32)
    scaler = fit_scaler(raw_mat, list(extractor.blocks))
    if scaler_out is not None:
        save_scaler(scaler, scaler_out)

    scaled = np.vstack([apply_scaler(row, scaler) for row in raw_mat])
    return np.ascontiguousarray(scaled, dtype=np.float32), extractor.version


def build_all(
    data_dir: Path,
    output_dir: Path,
    limit: int | None = None,
    sampling: str = "stratified",
    seed: int = 42,
    batch_size: int = 32,
    metric: str = "cosine",
    mock_traditional: bool = False,
    mock_dim: int = 144,
    traditional_npy: Path | None = None,
    offline_deep: bool = False,
    reuse_cache: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Executa extração, cache e construção dos índices FAISS via ImageRetrievalEngine."""
    cache_dir = output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = cache_dir / "manifest.json"
    deep_npy_path = cache_dir / "deep_embeddings.npy"
    trad_npy_path = cache_dir / "traditional_embeddings.npy"

    trad_mode = (
        "mock"
        if mock_traditional
        else ("external_npy" if traditional_npy is not None else "baseline")
    )

    items = collect_image_items(data_dir, limit=limit, sampling=sampling, seed=seed)
    n_items = len(items)

    cache_hit = False
    if reuse_cache and manifest_path.exists() and deep_npy_path.exists() and trad_npy_path.exists():
        cached_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            cached_manifest.get("n_items") == n_items
            and cached_manifest.get("seed") == seed
            and cached_manifest.get("sampling") == sampling
            and cached_manifest.get("traditional_mode") == trad_mode
            and cached_manifest.get("offline_deep") == bool(offline_deep)
            and [it["filepath"] for it in cached_manifest.get("items", [])]
            == [it["filepath"] for it in items]
        ):
            deep_vectors = np.load(deep_npy_path)
            trad_vectors = np.load(trad_npy_path)
            deep_version = str(cached_manifest["deep_version"])
            trad_version = str(cached_manifest["traditional_version"])
            cache_hit = True
            if verbose:
                print(f"Cache reutilizado de {cache_dir} ({n_items} imagens).")

    if not cache_hit:
        t0 = time.perf_counter()
        use_offline = offline_deep or (os.environ.get("CBIR_DEEP_OFFLINE") == "1")
        if verbose:
            mode_label = "offline (pesos aleatórios)" if use_offline else "facebook/dinov2-base"
            print(f"Carregando extrator DINOv2 ({mode_label})...")
        deep_extractor = (
            BaselineDeepExtractor.random_init()
            if use_offline
            else BaselineDeepExtractor()
        )
        deep_version = deep_extractor.version
        if verbose:
            print(f"Extraindo embeddings DINOv2 de {n_items} imagens (batch_size={batch_size})...")
        deep_vectors = extract_deep_batch(
            items, deep_extractor, batch_size=batch_size, verbose=verbose
        )
        if verbose:
            print(f"  -> DINOv2 concluído em {time.perf_counter() - t0:.1f}s | shape={deep_vectors.shape}")

        t1 = time.perf_counter()
        if mock_traditional:
            trad_vectors = generate_mock_traditional(n_items, dim=mock_dim, seed=seed)
            trad_version = f"mock-traditional-{mock_dim}d"
            if verbose:
                print(f"Gerados vetores mock tradicionais | shape={trad_vectors.shape}")
        elif traditional_npy is not None:
            loaded = np.load(traditional_npy)
            if loaded.ndim != 2 or loaded.shape[0] != n_items:
                raise ValueError(
                    f"Matriz {traditional_npy} tem shape {loaded.shape}, esperado ({n_items}, D)."
                )
            trad_vectors = np.ascontiguousarray(loaded, dtype=np.float32)
            trad_version = f"external-npy-{trad_vectors.shape[1]}d"
            if verbose:
                print(f"Carregados descritores externos | shape={trad_vectors.shape}")
        else:
            if verbose:
                print(f"Extraindo descritores tradicionais baseline de {n_items} imagens...")
            trad_vectors, trad_version = extract_traditional_baseline(
                items,
                scaler_out=cache_dir / "traditional.scaler.json",
                verbose=verbose,
            )
            if verbose:
                print(
                    f"  -> Tradicional concluído em {time.perf_counter() - t1:.1f}s "
                    f"| shape={trad_vectors.shape}"
                )

        np.save(deep_npy_path, deep_vectors)
        np.save(trad_npy_path, trad_vectors)
        manifest_payload = {
            "data_dir": _relative_or_abs(data_dir),
            "n_items": n_items,
            "n_classes": len({it["label"] for it in items}),
            "limit": limit,
            "sampling": sampling,
            "seed": seed,
            "offline_deep": bool(use_offline),
            "deep_version": deep_version,
            "deep_dim": int(deep_vectors.shape[1]),
            "traditional_mode": trad_mode,
            "traditional_version": trad_version,
            "traditional_dim": int(trad_vectors.shape[1]),
            "items": items,
        }
        manifest_path.write_text(
            json.dumps(manifest_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    engine = ImageRetrievalEngine(default_metric=metric)
    engine.build_index(
        approach="deep",
        vectors=deep_vectors,
        metadata=items,
        metric=metric,
        descriptor_version=deep_version,
    )
    engine.build_index(
        approach="traditional",
        vectors=trad_vectors,
        metadata=items,
        metric=metric,
        descriptor_version=trad_version,
    )
    saved = engine.save_index(output_dir)

    if verbose:
        print(f"\nÍndices salvos em {output_dir}:")
        for key, path in saved.items():
            size_kb = path.stat().st_size / 1024.0
            print(f"  - {key:12s}: {path.name} ({size_kb:.1f} KB)")

        reloaded = ImageRetrievalEngine()
        reloaded.load_index(output_dir)
        sample_item = items[0]
        top3 = reloaded.search(
            deep_vectors[0],
            approach="deep",
            top_k=3,
            exclude_image_id=sample_item["image_id"],
        )
        print(
            f"\nSanidade (consulta={sample_item['filename']}, label={sample_item['label']}):"
        )
        for res in top3:
            print(
                f"  #{res['rank']} {res['filename']} (label={res['label']}) "
                f"score={res['score']:.4f} dist={res['distance']:.4f}"
            )

    return {
        "n_items": n_items,
        "output_dir": output_dir,
        "cache_dir": cache_dir,
        "saved": saved,
        "stats": engine.get_stats(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=default_data_dir(),
        help="Diretório raiz contendo as pastas por classe/objeto.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "index" / "ri",
        help="Diretório de saída para .index, metadata.json e cache .npy.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Subamostra N imagens da coleção (padrão: toda a base).",
    )
    parser.add_argument(
        "--sampling",
        choices=("stratified", "random"),
        default="stratified",
        help="Estratégia de subamostragem quando --limit é usado.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Semente determinística.")
    parser.add_argument("--batch-size", type=int, default=32, help="Tamanho do lote DINOv2.")
    parser.add_argument(
        "--metric",
        choices=("cosine", "l2"),
        default="cosine",
        help="Métrica inicial dos índices persistidos.",
    )
    parser.add_argument(
        "--mock-traditional",
        action="store_true",
        help="Gera vetores aleatórios normalizados temporários para a abordagem tradicional.",
    )
    parser.add_argument(
        "--mock-dim",
        type=int,
        default=144,
        help="Dimensionalidade D dos vetores mock tradicionais.",
    )
    parser.add_argument(
        "--traditional-npy",
        type=Path,
        default=None,
        help="Arquivo .npy externo (N, D) para a abordagem tradicional.",
    )
    parser.add_argument(
        "--offline-deep",
        action="store_true",
        help="Usa DINOv2 com pesos aleatórios apenas para testes offline.",
    )
    parser.add_argument(
        "--reuse-cache",
        action="store_true",
        help="Reaproveita embeddings .npy já extraídos em cache se o manifesto coincidir.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_all(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        limit=args.limit,
        sampling=args.sampling,
        seed=args.seed,
        batch_size=args.batch_size,
        metric=args.metric,
        mock_traditional=args.mock_traditional,
        mock_dim=args.mock_dim,
        traditional_npy=args.traditional_npy,
        offline_deep=args.offline_deep,
        reuse_cache=args.reuse_cache,
        verbose=True,
    )


if __name__ == "__main__":
    main()