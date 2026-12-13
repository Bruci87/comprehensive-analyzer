"""Pipeline de ingestão, compartilhado entre a API e a ingestão em lote.

Existe para que haja **um** caminho de código entre a imagem e o vetor indexado.
`featurize` é chamada tanto na indexação quanto na consulta: não há dois caminhos
para manter em sincronia, e por isso o RN07 é satisfeito por construção.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from server import config
from server.extractors.base import FeatureExtractor, apply_scaler
from server.index_service import IndexService
from server.repository import Repository


def decode_image(raw: bytes) -> np.ndarray:
    """Bytes -> imagem BGR de 3 canais.

    Imagens em tons de cinza (1 canal) e com canal alfa (4 canais) são convertidas
    aqui, uma vez, em vez de em cada extrator.
    """
    if not raw:
        raise ValueError("conteúdo vazio")
    buffer = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("não foi possível decodificar o conteúdo como imagem")

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif image.shape[2] == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(image, dtype=np.uint8)


def make_thumbnail(image_bgr: np.ndarray, max_side: int = config.THUMB_MAX_SIDE) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    scale = max_side / float(max(h, w))
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(image_bgr, size, interpolation=interpolation)


class IngestService:
    def __init__(
        self,
        repo: Repository,
        indices: dict[str, IndexService],
        extractors: dict[str, FeatureExtractor],
        scalers: dict[str, dict],
        collection_dir: str | Path = config.COLLECTION_DIR,
        thumbs_dir: str | Path = config.THUMBS_DIR,
    ):
        self.repo = repo
        self.indices = indices
        self.extractors = extractors
        self.scalers = scalers
        self.collection_dir = Path(collection_dir)
        self.thumbs_dir = Path(thumbs_dir)
        self.collection_dir.mkdir(parents=True, exist_ok=True)
        self.thumbs_dir.mkdir(parents=True, exist_ok=True)

    def featurize(self, image_bgr: np.ndarray, approach: str) -> np.ndarray:
        """Extrai e normaliza. **A consulta chama esta mesma função** (RN07)."""
        extractor = self.extractors[approach]
        raw = extractor.extract(image_bgr)
        return apply_scaler(raw, self.scalers[approach])

    def raw_features(self, image_bgr: np.ndarray, approach: str) -> np.ndarray:
        """Vetor antes da normalização, para ajustar o scaler e para inspeção."""
        return self.extractors[approach].extract(image_bgr)

    def ingest_bytes(self, raw: bytes, filename: str, label: str | None = None,
                     decoded: np.ndarray | None = None) -> dict:
        image = decode_image(raw) if decoded is None else decoded
        sha256 = hashlib.sha256(raw).hexdigest()
        height, width = image.shape[:2]

        stored_name = f"{sha256}.png"
        image_id, created = self.repo.add_image(
            sha256, filename, stored_name, label, int(width), int(height)
        )
        if not created:
            return {"id": image_id, "sha256": sha256, "created": False, "indexed": []}

        cv2.imwrite(str(self.collection_dir / stored_name), image)
        cv2.imwrite(
            str(self.thumbs_dir / f"{sha256}.jpg"),
            make_thumbnail(image),
            [int(cv2.IMWRITE_JPEG_QUALITY), 85],
        )

        indexed = []
        for approach, extractor in self.extractors.items():
            vector = self.featurize(image, approach)
            index = self.indices[approach]
            index.add(vector.reshape(1, -1), [image_id])
            self.repo.set_index_state(
                approach, extractor.version, extractor.dim, index.index_type, index.size()
            )
            indexed.append(approach)

        return {"id": image_id, "sha256": sha256, "created": True, "indexed": indexed}

    def save_indices(self) -> None:
        for index in self.indices.values():
            index.save()

    def image_path(self, row: dict) -> Path:
        return self.collection_dir / row["path"]

    def thumb_path(self, row: dict) -> Path:
        return self.thumbs_dir / f"{row['sha256']}.jpg"

    def read_image(self, row: dict) -> np.ndarray:
        """Relê a imagem do disco, para as rotas de inspeção."""
        image = cv2.imread(str(self.image_path(row)), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(self.image_path(row))
        return image
