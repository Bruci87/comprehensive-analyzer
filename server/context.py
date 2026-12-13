"""Estado carregado uma vez por processo: extratores, índices, scalers, ingestão.

Vive fora de `main` para que a ingestão em lote e o harness de experimento montem
exatamente o mesmo estado que o servidor, sem passar pela camada HTTP.
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import HTTPException

from server import config
from server.extractors.base import identity_scaler, load_scaler
from server.extractors.baseline_deep import BaselineDeepExtractor
from server.extractors.baseline_traditional import BaselineTraditionalExtractor
from server.index_service import IndexService
from server.ingest import IngestService
from server.repository import Repository


class Context:
    """Estado carregado uma vez por processo: extratores, índices, scalers."""

    def __init__(self, root: Path, deep_extractor=None, index_type: str | None = None):
        self.root = Path(root)
        self.data_dir = self.root / "data"
        self.index_dir = self.data_dir / "index"
        self.metrics_csv = self.data_dir / "metrics.csv"
        self.index_type = index_type or config.DEFAULT_INDEX_TYPE
        for d in (self.data_dir, self.index_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.repo = Repository(self.index_dir / "metadata.db")
        self.repo.init_schema()

        if deep_extractor is None:
            # Ambientes sem acesso ao repositório de pesos podem subir o sistema
            # inteiro; a versão do descritor declara que não é pré-treinado, e a
            # guarda de obsolescência impede reaproveitar o índice depois.
            deep_extractor = (
                BaselineDeepExtractor.random_init()
                if os.environ.get("CBIR_DEEP_OFFLINE") == "1"
                else BaselineDeepExtractor()
            )

        self.extractors = {
            "traditional": BaselineTraditionalExtractor(),
            "deep": deep_extractor,
        }

        self.indices, self.scalers = {}, {}
        for name, extractor in self.extractors.items():
            service = IndexService(name, extractor.dim, self.index_type, self.index_dir)
            service.load()
            self.indices[name] = service

            path = self.index_dir / f"{name}.scaler.json"
            self.scalers[name] = (
                load_scaler(path) if path.exists()
                else identity_scaler(extractor.dim, extractor.blocks)
            )

        self.ingest = IngestService(
            repo=self.repo, indices=self.indices, extractors=self.extractors,
            scalers=self.scalers,
            collection_dir=self.data_dir / "collection",
            thumbs_dir=self.data_dir / "thumbs",
        )
        self.stale: set[str] = set()
        self.refresh_staleness()

    def refresh_staleness(self) -> None:
        """Marca as abordagens cujo índice foi construído com outro descritor.

        Uma divergência aqui não impede o servidor de subir: ela torna a consulta
        daquela abordagem um erro explícito, em vez de um resultado ordenado e errado.
        """
        self.stale.clear()
        for name, extractor in self.extractors.items():
            index = self.indices[name]
            # Um indice de outra dimensionalidade nao foi carregado: trocar
            # dinov2-base por dinov2-small mantem a mesma `version` e so a
            # dimensionalidade denuncia a incompatibilidade.
            if index.dimension_mismatch is not None:
                self.stale.add(name)
                continue
            state = self.repo.get_index_state(name)
            if state and state["descriptor_version"] != extractor.version:
                self.stale.add(name)
            elif state and int(state["dim"]) != extractor.dim:
                self.stale.add(name)

    def require_fresh(self, approach: str) -> None:
        if approach in self.stale:
            state = self.repo.get_index_state(approach)
            raise HTTPException(
                status_code=409,
                detail=(
                    f"índice da abordagem '{approach}' é incompatível com o extrator "
                    f"carregado ('{self.extractors[approach].version}', "
                    f"{self.extractors[approach].dim} dimensões). Reindexe a coleção."
                ),
            )

    def row_or_404(self, image_id: int) -> dict:
        rows = self.repo.get_by_ids([image_id])
        if not rows:
            raise HTTPException(status_code=404, detail=f"imagem {image_id} não encontrada")
        return rows[0]
