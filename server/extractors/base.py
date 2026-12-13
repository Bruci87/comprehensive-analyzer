"""A única costura entre o servidor e as técnicas de Processamento Digital de Imagens.

O servidor não conhece segmentação, momentos nem transformers: conhece
`FeatureExtractor`. A mesma função `extract` é chamada na indexação e na consulta,
o que satisfaz o RN07 por construção, e não por disciplina.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple, Protocol, runtime_checkable

import numpy as np

EPS_STD = 1e-8
EPS_NORM = 1e-12


class BlockSpec(NamedTuple):
    """Fatia nomeada do vetor de características.

    Existe para que os experimentos possam medir a sensibilidade de cada família de
    descritores e fazer ablação sem reextrair a coleção (anti-objetivo A3).
    """

    name: str
    start: int
    end: int
    weight: float = 1.0


@runtime_checkable
class FeatureExtractor(Protocol):
    name: str
    dim: int
    version: str
    blocks: list[BlockSpec]

    def extract(self, image_bgr: np.ndarray) -> np.ndarray:
        """Recebe imagem BGR (OpenCV). Devolve vetor float32 de shape (dim,).

        Determinística: a mesma entrada produz sempre a mesma saída.
        """
        ...


def l2_normalize(v: np.ndarray) -> np.ndarray:
    """Normaliza para norma unitária. Vetor nulo é devolvido como está, sem NaN."""
    v = np.asarray(v, dtype=np.float32)
    norm = float(np.linalg.norm(v))
    if norm < EPS_NORM:
        return v.astype(np.float32, copy=True)
    return (v / norm).astype(np.float32)


def _validate_blocks(blocks: list[BlockSpec], dim: int) -> None:
    if not blocks:
        raise ValueError("mapa de blocos vazio")
    ordered = sorted(blocks, key=lambda b: b.start)
    if ordered[0].start != 0 or ordered[-1].end != dim:
        raise ValueError(
            f"blocos cobrem [{ordered[0].start}, {ordered[-1].end}), esperado [0, {dim})"
        )
    for a, b in zip(ordered, ordered[1:]):
        if a.end != b.start:
            raise ValueError(f"blocos '{a.name}' e '{b.name}' não são contíguos")


def fit_scaler(vectors: np.ndarray, blocks: list[BlockSpec]) -> dict:
    """Ajusta média e desvio por dimensão sobre os vetores brutos da coleção."""
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2:
        raise ValueError(f"esperado array 2-D, recebido shape {vectors.shape}")
    dim = int(vectors.shape[1])
    _validate_blocks(blocks, dim)
    return {
        "dim": dim,
        "mean": np.mean(vectors, axis=0).astype(float).tolist(),
        "std": np.std(vectors, axis=0).astype(float).tolist(),
        "blocks": [
            {"name": b.name, "start": b.start, "end": b.end, "weight": b.weight}
            for b in blocks
        ],
    }


def identity_scaler(dim: int, blocks: list[BlockSpec]) -> dict:
    """Scaler neutro, para extratores cuja saída já é comparável (ex.: DINOv2)."""
    _validate_blocks(blocks, dim)
    return {
        "dim": dim,
        "mean": [0.0] * dim,
        "std": [1.0] * dim,
        "blocks": [
            {"name": b.name, "start": b.start, "end": b.end, "weight": b.weight}
            for b in blocks
        ],
    }


def scaler_blocks(scaler: dict) -> list[BlockSpec]:
    return [
        BlockSpec(b["name"], int(b["start"]), int(b["end"]), float(b["weight"]))
        for b in scaler["blocks"]
    ]


def apply_scaler(vector: np.ndarray, scaler: dict) -> np.ndarray:
    """z-score por dimensão, L2 por bloco, peso do bloco, L2 global.

    A normalização por bloco, e não global, impede que um bloco longo (o histograma
    de cor, com 96 dimensões) domine um bloco curto (os 7 momentos de Hu) e reduza o
    cosseno a uma busca por histograma de cor.
    """
    v = np.asarray(vector, dtype=np.float32).ravel()
    dim = int(scaler["dim"])
    if v.shape[0] != dim:
        raise ValueError(f"vetor de dimensão {v.shape[0]}, scaler espera {dim}")

    mean = np.asarray(scaler["mean"], dtype=np.float32)
    std = np.maximum(np.asarray(scaler["std"], dtype=np.float32), EPS_STD)
    z = (v - mean) / std

    out = np.zeros(dim, dtype=np.float32)
    for b in scaler_blocks(scaler):
        out[b.start:b.end] = l2_normalize(z[b.start:b.end]) * np.float32(b.weight)
    return l2_normalize(out)


def save_scaler(scaler: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scaler, indent=2), encoding="utf-8")


def load_scaler(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_blocks(blocks: list[BlockSpec], path: str | Path) -> None:
    """Mapa de blocos legível, consumido pelos experimentos dos outros papéis (RF09)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {"name": b.name, "start": b.start, "end": b.end, "weight": b.weight}
        for b in blocks
    ]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
