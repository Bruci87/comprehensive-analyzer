"""Indexação e recuperação por similaridade com FAISS (RN02).

Métrica: produto interno sobre vetores L2-normalizados, que é matematicamente
idêntico à similaridade de cosseno. Métrica única para as duas abordagens, para que
qualquer diferença observada nos resultados seja atribuível à representação.

`IndexFlatIP` é exaustivo, portanto exato, e serve como verdade de referência.
`IndexIVFFlat` e `IndexHNSWFlat` existem como variáveis independentes do experimento
de escalabilidade, não como configuração de produção.
"""
from __future__ import annotations

import math
from pathlib import Path

import faiss
import numpy as np

INDEX_TYPES = ("IndexFlatIP", "IndexIVFFlat", "IndexHNSWFlat")

HNSW_M = 32
IVF_MIN_NLIST = 1


def build_index(dim: int, index_type: str, n_hint: int = 0) -> faiss.Index:
    """Cria o índice, sempre envolto em `IndexIDMap2`.

    `IndexIDMap2` desacopla o identificador da imagem da posição interna no índice,
    o que permite reindexar sem invalidar os metadados do SQLite.
    """
    if index_type not in INDEX_TYPES:
        raise ValueError(f"tipo de índice desconhecido: {index_type!r}; use um de {INDEX_TYPES}")

    if index_type == "IndexFlatIP":
        base = faiss.IndexFlatIP(dim)
    elif index_type == "IndexIVFFlat":
        nlist = max(IVF_MIN_NLIST, int(math.sqrt(max(n_hint, 1))))
        quantizer = faiss.IndexFlatIP(dim)
        base = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        base.nprobe = max(1, nlist // 4)
    else:
        base = faiss.IndexHNSWFlat(dim, HNSW_M, faiss.METRIC_INNER_PRODUCT)

    return faiss.IndexIDMap2(base)


class IndexService:
    def __init__(self, approach: str, dim: int, index_type: str, index_dir: str | Path,
                 n_hint: int = 0):
        if index_type not in INDEX_TYPES:
            raise ValueError(f"tipo de índice desconhecido: {index_type!r}")
        self.approach = approach
        self.dim = int(dim)
        self.index_type = index_type
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        # Tamanho esperado da colecao. A ingestao adiciona um vetor por chamada,
        # entao sem esta dica o IVF seria particionado para n=1, isto e, nlist=1,
        # o que o torna exaustivo e identico ao IndexFlatIP.
        self.n_hint = int(n_hint)
        self.dimension_mismatch: int | None = None
        self._index: faiss.Index | None = None
        # O IVF precisa de pelo menos `nlist` pontos para treinar, e a ingestao
        # entrega um vetor por chamada. Os primeiros vetores ficam aqui ate dar
        # para treinar; qualquer leitura do indice esvazia o buffer antes.
        self._pending: list[tuple[np.ndarray, list[int]]] = []

    @property
    def path(self) -> Path:
        return self.index_dir / f"{self.approach}.faiss"

    def _ensure(self, n_hint: int = 0) -> faiss.Index:
        if self._index is None:
            self._index = build_index(self.dim, self.index_type, max(n_hint, self.n_hint))
        return self._index

    def _as_matrix(self, vectors: np.ndarray) -> np.ndarray:
        m = np.asarray(vectors, dtype=np.float32)
        if m.ndim == 1:
            m = m.reshape(1, -1)
        if m.shape[1] != self.dim:
            raise ValueError(f"vetores de dimensão {m.shape[1]}, índice espera {self.dim}")
        return np.ascontiguousarray(m, dtype=np.float32)

    def add(self, vectors: np.ndarray, ids: list[int]) -> None:
        m = self._as_matrix(vectors)
        if len(ids) != m.shape[0]:
            raise ValueError(f"{m.shape[0]} vetores contra {len(ids)} ids")
        index = self._ensure(n_hint=m.shape[0])

        if not index.is_trained:
            self._pending.append((m, list(ids)))
            if self._pending_count() >= self._training_points_needed():
                self._flush()
            return

        index.add_with_ids(m, np.asarray(ids, dtype=np.int64))

    def _pending_count(self) -> int:
        return sum(block.shape[0] for block, _ in self._pending)

    def _training_points_needed(self) -> int:
        index = self._ensure()
        base = faiss.downcast_index(index.index) if hasattr(index, "index") else None
        return int(getattr(base, "nlist", 1) or 1)

    def _flush(self) -> None:
        """Treina com os vetores acumulados e os insere.

        Se a colecao inteira for menor que o numero de particoes pedido, o indice e
        reconstruido com menos particoes: e melhor um IVF mais grosso que um erro de
        treino no meio da ingestao.
        """
        if not self._pending:
            return
        matrix = np.ascontiguousarray(
            np.vstack([block for block, _ in self._pending]), dtype=np.float32
        )
        ids = [i for _, batch in self._pending for i in batch]
        self._pending = []

        needed = self._training_points_needed()
        if matrix.shape[0] < needed:
            self._index = build_index(self.dim, self.index_type, matrix.shape[0])

        index = self._ensure()
        if not index.is_trained:
            index.train(matrix)
        index.add_with_ids(matrix, np.asarray(ids, dtype=np.int64))

    def search(self, query: np.ndarray, k: int) -> tuple[list[int], list[float]]:
        """Devolve `(ids, escores)` em ordem decrescente de similaridade.

        O FAISS devolve `id = -1` nas posições que não pôde preencher, quando `k`
        excede o número de vetores indexados. Essas posições são filtradas aqui, pois
        de outro modo vazariam para o JOIN com os metadados.
        """
        q = self._as_matrix(query)
        self._flush()
        if self._index is None or self._index.ntotal == 0:
            return [], []
        scores, ids = self._index.search(q, min(k, self._index.ntotal))
        pairs = [
            (int(i), float(s))
            for i, s in zip(ids[0].tolist(), scores[0].tolist())
            if i != -1
        ]
        pairs.sort(key=lambda p: p[1], reverse=True)
        return [p[0] for p in pairs], [p[1] for p in pairs]

    def save(self) -> None:
        self._flush()
        if self._index is None:
            return
        faiss.write_index(self._index, str(self.path))

    def load(self) -> bool:
        """Carrega o indice do disco, recusando um de outra dimensionalidade.

        Trocar dinov2-base por dinov2-small mantem a mesma `version` mas muda a
        dimensionalidade. Sem esta verificacao o FAISS morre num assert interno
        durante a busca, e a API devolve 500 em vez de 409.
        """
        self.dimension_mismatch = None
        if not self.path.exists():
            return False
        index = faiss.read_index(str(self.path))
        if index.d != self.dim:
            self.dimension_mismatch = int(index.d)
            return False
        self._index = index
        return True

    def size(self) -> int:
        buffered = self._pending_count() if self._pending else 0
        return buffered + (0 if self._index is None else int(self._index.ntotal))

    def disk_bytes(self) -> int:
        return self.path.stat().st_size if self.path.exists() else 0

    def nlist(self) -> int | None:
        """Numero de particoes do IVF, ou None para os demais tipos."""
        self._flush()
        if self._index is None:
            return None
        base = faiss.downcast_index(self._index.index) if hasattr(self._index, "index") else None
        return int(base.nlist) if base is not None and hasattr(base, "nlist") else None

    def reset(self) -> None:
        self._pending = []
        self._index = None
        if self.path.exists():
            self.path.unlink()
