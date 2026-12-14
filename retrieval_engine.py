"""Motor de indexação e busca vetorial em Python puro com FAISS.

Desacoplado de frameworks web e de bancos SQLite para ser importado diretamente
por scripts CLI, pipelines de avaliação experimental ou futuras APIs REST.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import faiss
import numpy as np

VALID_APPROACHES = ("deep", "traditional")
VALID_METRICS = ("cosine", "l2")
VALID_INDEX_TYPES = ("flat", "ivf", "hnsw")


@dataclass
class ApproachIndex:
    """Estado em memória de um índice FAISS e seus metadados associados."""

    approach: str
    dim: int
    metric: str
    normalize_l2: bool
    index_type: str
    faiss_index: faiss.Index
    metadata: dict[int, dict[str, Any]] = field(default_factory=dict)
    descriptor_version: str | None = None
    params: dict[str, Any] = field(default_factory=dict)


def _prepare_matrix(
    vectors: np.ndarray,
    expected_dim: int | None = None,
    normalize: bool = False,
) -> np.ndarray:
    """Valida shape/finitude, garante float32 C-contíguo em cópia segura e normaliza opcionalmente."""
    arr = np.asarray(vectors)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim != 2:
        raise ValueError(f"Esperado array 1D ou 2D, recebido shape {arr.shape}.")

    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Vetor ou matriz vazia não suportada: shape {arr.shape}.")

    if expected_dim is not None and arr.shape[1] != expected_dim:
        raise ValueError(
            f"Dimensão incompatível: recebido {arr.shape[1]}, esperado {expected_dim}."
        )

    # Cópia explícita em float32 C-contíguo evita mutar o array do chamador com normalize_L2.
    mat = np.array(arr, dtype=np.float32, copy=True, order="C")
    if not np.all(np.isfinite(mat)):
        raise ValueError("Os vetores contêm valores não finitos (NaN ou Inf).")

    if normalize:
        faiss.normalize_L2(mat)
        np.nan_to_num(mat, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    return mat


def _normalize_metadata_item(item: dict[str, Any], default_id: int) -> dict[str, Any]:
    return {
        "image_id": item.get("image_id", default_id),
        "filename": str(item["filename"]),
        "filepath": str(item["filepath"]),
        "label": item.get("label"),
    }


def _set_ivf_nprobe(index: faiss.Index, nprobe: int) -> None:
    try:
        downcast = faiss.downcast_index(index)
        if hasattr(downcast, "nprobe"):
            downcast.nprobe = int(nprobe)
            return
    except Exception:
        pass
    if hasattr(index, "nprobe"):
        index.nprobe = int(nprobe)


def _set_hnsw_ef_search(index: faiss.Index, ef_search: int) -> None:
    try:
        downcast = faiss.downcast_index(index)
        if hasattr(downcast, "hnsw"):
            downcast.hnsw.efSearch = int(ef_search)
            return
    except Exception:
        pass
    if hasattr(index, "hnsw"):
        index.hnsw.efSearch = int(ef_search)


class ImageRetrievalEngine:
    """Gerencia índices FAISS separados para as abordagens 'deep' e 'traditional'."""

    def __init__(self, default_metric: str = "cosine") -> None:
        if default_metric not in VALID_METRICS:
            raise ValueError(
                f"Métrica inválida: {default_metric!r}. Use uma de {VALID_METRICS}."
            )
        self.default_metric = default_metric
        self._indices: dict[str, ApproachIndex] = {}

    @property
    def approaches(self) -> tuple[str, ...]:
        return tuple(self._indices.keys())

    def get_entry(self, approach: str) -> ApproachIndex:
        if approach not in self._indices:
            raise KeyError(f"Índice da abordagem {approach!r} não está carregado.")
        return self._indices[approach]

    def build_index(
        self,
        approach: str,
        vectors: np.ndarray,
        metadata: list[dict[str, Any]],
        metric: str | None = None,
        normalize_l2: bool | None = None,
        index_type: str = "flat",
        descriptor_version: str | None = None,
        nlist: int | None = None,
        nprobe: int | None = None,
        hnsw_m: int = 32,
        ef_search: int = 64,
    ) -> None:
        """Constrói (ou substitui) o índice FAISS de uma abordagem a partir de vetores NumPy."""
        if approach not in VALID_APPROACHES:
            raise ValueError(
                f"Abordagem inválida: {approach!r}. Use uma de {VALID_APPROACHES}."
            )
        eff_metric = metric or self.default_metric
        if eff_metric not in VALID_METRICS:
            raise ValueError(
                f"Métrica inválida: {eff_metric!r}. Use uma de {VALID_METRICS}."
            )
        if index_type not in VALID_INDEX_TYPES:
            raise ValueError(
                f"Tipo de índice inválido: {index_type!r}. Use um de {VALID_INDEX_TYPES}."
            )

        norm_flag = True if eff_metric == "cosine" else bool(normalize_l2)
        mat = _prepare_matrix(vectors, expected_dim=None, normalize=norm_flag)
        n_vecs, dim = int(mat.shape[0]), int(mat.shape[1])

        if len(metadata) != n_vecs:
            raise ValueError(
                f"Quantidade de metadados ({len(metadata)}) difere do número de vetores ({n_vecs})."
            )

        params: dict[str, Any] = {}
        if index_type == "flat":
            faiss_index = (
                faiss.IndexFlatIP(dim)
                if eff_metric == "cosine"
                else faiss.IndexFlatL2(dim)
            )
        elif index_type == "ivf":
            faiss_metric = (
                faiss.METRIC_INNER_PRODUCT
                if eff_metric == "cosine"
                else faiss.METRIC_L2
            )
            quantizer = (
                faiss.IndexFlatIP(dim)
                if eff_metric == "cosine"
                else faiss.IndexFlatL2(dim)
            )
            eff_nlist = max(1, min(nlist or int(math.sqrt(max(n_vecs, 1))), n_vecs))
            faiss_index = faiss.IndexIVFFlat(quantizer, dim, eff_nlist, faiss_metric)
            faiss_index.train(mat)
            eff_nprobe = min(
                max(1, nprobe if nprobe is not None else max(1, eff_nlist // 4)),
                eff_nlist,
            )
            _set_ivf_nprobe(faiss_index, eff_nprobe)
            params = {"nlist": eff_nlist, "nprobe": eff_nprobe}
        else:
            faiss_metric = (
                faiss.METRIC_INNER_PRODUCT
                if eff_metric == "cosine"
                else faiss.METRIC_L2
            )
            faiss_index = faiss.IndexHNSWFlat(dim, int(hnsw_m), faiss_metric)
            ef_construction = max(40, int(ef_search))
            faiss_index.hnsw.efConstruction = ef_construction
            _set_hnsw_ef_search(faiss_index, int(ef_search))
            params = {
                "hnsw_m": int(hnsw_m),
                "ef_construction": ef_construction,
                "ef_search": int(ef_search),
            }

        faiss_index.add(mat)
        metadata_map = {
            idx: _normalize_metadata_item(item, default_id=idx)
            for idx, item in enumerate(metadata)
        }

        self._indices[approach] = ApproachIndex(
            approach=approach,
            dim=dim,
            metric=eff_metric,
            normalize_l2=norm_flag,
            index_type=index_type,
            faiss_index=faiss_index,
            metadata=metadata_map,
            descriptor_version=descriptor_version,
            params=params,
        )

    def add_vectors(
        self,
        approach: str,
        vectors: np.ndarray,
        metadata: list[dict[str, Any]],
        metric: str | None = None,
        normalize_l2: bool | None = None,
        index_type: str = "flat",
        descriptor_version: str | None = None,
        **kwargs: Any,
    ) -> list[int]:
        """Adiciona vetores ao índice existente (ou cria um novo se ainda não existir)."""
        if approach not in self._indices:
            self.build_index(
                approach=approach,
                vectors=vectors,
                metadata=metadata,
                metric=metric,
                normalize_l2=normalize_l2,
                index_type=index_type,
                descriptor_version=descriptor_version,
                **kwargs,
            )
            return list(range(len(metadata)))

        entry = self._indices[approach]
        mat = _prepare_matrix(vectors, expected_dim=entry.dim, normalize=entry.normalize_l2)
        if len(metadata) != mat.shape[0]:
            raise ValueError(
                f"Quantidade de metadados ({len(metadata)}) difere do número de vetores ({mat.shape[0]})."
            )

        start_id = int(entry.faiss_index.ntotal)
        entry.faiss_index.add(mat)
        assigned_ids: list[int] = []
        for offset, item in enumerate(metadata):
            internal_id = start_id + offset
            entry.metadata[internal_id] = _normalize_metadata_item(item, default_id=internal_id)
            assigned_ids.append(internal_id)
        return assigned_ids

    def search(
        self,
        query_vector: np.ndarray,
        approach: str,
        top_k: int = 5,
        exclude_image_id: int | str | None = None,
    ) -> list[dict[str, Any]]:
        """Consulta o índice FAISS da abordagem e retorna lista serializável em JSON."""
        if top_k <= 0:
            raise ValueError(f"top_k deve ser positivo, recebido {top_k}.")
        entry = self.get_entry(approach)

        q = _prepare_matrix(
            query_vector,
            expected_dim=entry.dim,
            normalize=entry.normalize_l2,
        )
        if q.shape[0] != 1:
            raise ValueError(
                f"search() espera exatamente 1 vetor de consulta, recebido shape {q.shape}."
            )

        ntotal = int(entry.faiss_index.ntotal)
        if ntotal == 0:
            return []

        k_fetch = min(ntotal, int(top_k) + (4 if exclude_image_id is not None else 0))
        raw_values, raw_ids = entry.faiss_index.search(q, k_fetch)

        exclude_key = str(exclude_image_id) if exclude_image_id is not None else None
        candidates: list[dict[str, Any]] = []
        for raw_val, internal_id in zip(raw_values[0].tolist(), raw_ids[0].tolist()):
            if internal_id == -1:
                continue
            meta = entry.metadata.get(int(internal_id))
            if meta is None:
                continue
            if exclude_key is not None and str(meta["image_id"]) == exclude_key:
                continue

            if entry.metric == "cosine":
                score = float(raw_val)
                distance = float(max(0.0, 1.0 - score))
            else:
                distance = float(math.sqrt(max(0.0, float(raw_val))))
                score = float(1.0 / (1.0 + distance))

            candidates.append(
                {
                    "image_id": meta["image_id"],
                    "filename": meta["filename"],
                    "filepath": meta["filepath"],
                    "label": meta["label"],
                    "score": score,
                    "distance": distance,
                }
            )

        candidates.sort(key=lambda item: (-item["score"], item["distance"]))
        selected = candidates[: int(top_k)]
        for rank, item in enumerate(selected, start=1):
            item["rank"] = rank

        return [
            {
                "rank": item["rank"],
                "image_id": item["image_id"],
                "filename": item["filename"],
                "filepath": item["filepath"],
                "label": item["label"],
                "score": item["score"],
                "distance": item["distance"],
            }
            for item in selected
        ]

    def save_index(self, index_dir: str | Path) -> dict[str, Path]:
        """Persiste os arquivos .index do FAISS e o metadata.json em index_dir."""
        target_dir = Path(index_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        meta_path = target_dir / "metadata.json"

        payload: dict[str, Any] = {"approaches": {}}
        if meta_path.exists():
            try:
                existing = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(existing, dict) and isinstance(existing.get("approaches"), dict):
                    payload = existing
            except json.JSONDecodeError:
                payload = {"approaches": {}}

        saved_paths: dict[str, Path] = {"metadata": meta_path}
        for approach, entry in self._indices.items():
            index_filename = f"{approach}.index"
            index_path = target_dir / index_filename
            faiss.write_index(entry.faiss_index, str(index_path))
            saved_paths[approach] = index_path

            payload["approaches"][approach] = {
                "index_file": index_filename,
                "dim": int(entry.dim),
                "metric": entry.metric,
                "normalize_l2": bool(entry.normalize_l2),
                "index_type": entry.index_type,
                "n_vectors": int(entry.faiss_index.ntotal),
                "descriptor_version": entry.descriptor_version,
                "params": dict(entry.params),
                "items": {
                    str(internal_id): meta
                    for internal_id, meta in sorted(entry.metadata.items())
                },
            }

        meta_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return saved_paths

    def load_index(
        self,
        index_dir: str | Path,
        approaches: list[str] | None = None,
    ) -> list[str]:
        """Carrega índices .index e metadata.json a partir de index_dir."""
        source_dir = Path(index_dir)
        meta_path = source_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Arquivo metadata.json não encontrado em {source_dir}.")

        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        saved_approaches = payload.get("approaches", {})
        targets = approaches or list(saved_approaches.keys())

        loaded: list[str] = []
        for approach in targets:
            if approach not in saved_approaches:
                raise KeyError(
                    f"Abordagem {approach!r} não encontrada em {meta_path}."
                )
            info = saved_approaches[approach]
            index_path = source_dir / info["index_file"]
            if not index_path.exists():
                raise FileNotFoundError(f"Arquivo de índice ausente: {index_path}.")

            faiss_index = faiss.read_index(str(index_path))
            expected_dim = int(info["dim"])
            if int(faiss_index.d) != expected_dim:
                raise ValueError(
                    f"Dimensão do arquivo {index_path} ({faiss_index.d}) difere "
                    f"do metadata.json ({expected_dim})."
                )

            index_type = str(info.get("index_type", "flat"))
            params = dict(info.get("params", {}))
            if index_type == "ivf" and "nprobe" in params:
                _set_ivf_nprobe(faiss_index, int(params["nprobe"]))
            elif index_type == "hnsw" and "ef_search" in params:
                _set_hnsw_ef_search(faiss_index, int(params["ef_search"]))

            raw_items = info.get("items", {})
            metadata_map = {int(k): v for k, v in raw_items.items()}
            self._indices[approach] = ApproachIndex(
                approach=approach,
                dim=expected_dim,
                metric=str(info["metric"]),
                normalize_l2=bool(info["normalize_l2"]),
                index_type=index_type,
                faiss_index=faiss_index,
                metadata=metadata_map,
                descriptor_version=info.get("descriptor_version"),
                params=params,
            )
            loaded.append(approach)

        return loaded

    def get_stats(self) -> dict[str, Any]:
        """Retorna resumo serializável em JSON dos índices carregados."""
        return {
            "faiss_version": faiss.__version__,
            "approaches": {
                approach: {
                    "dim": entry.dim,
                    "metric": entry.metric,
                    "normalize_l2": entry.normalize_l2,
                    "index_type": entry.index_type,
                    "n_vectors": int(entry.faiss_index.ntotal),
                    "descriptor_version": entry.descriptor_version,
                    "params": dict(entry.params),
                }
                for approach, entry in self._indices.items()
            },
        }