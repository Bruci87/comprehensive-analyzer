"""Testes do serviço de índice vetorial (RN02, RN06)."""
import numpy as np
import pytest

from server.index_service import IndexService


def _l2_rows(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    return (a / np.linalg.norm(a, axis=1, keepdims=True)).astype(np.float32)


def _vecs(n, d, seed=0):
    return _l2_rows(np.random.default_rng(seed).random((n, d)))


@pytest.fixture()
def svc(tmp_path):
    return IndexService("traditional", 8, "IndexFlatIP", tmp_path)


def test_search_retrieves_identical_vector_first(svc):
    # Corretude da linha de base exata: um vetor indexado é o seu próprio vizinho
    # mais próximo, com similaridade de cosseno 1.
    vecs = _vecs(10, 8)
    svc.add(vecs, list(range(100, 110)))
    ids, scores = svc.search(vecs[4:5], k=1)
    assert ids == [104]
    assert np.isclose(scores[0], 1.0, atol=1e-5)


def test_search_returns_scores_in_descending_order(svc):
    vecs = _vecs(20, 8)
    svc.add(vecs, list(range(20)))
    _, scores = svc.search(vecs[0:1], k=5)
    assert scores == sorted(scores, reverse=True)


def test_search_with_k_greater_than_index_size_omits_padding(svc):
    # O FAISS preenche as posições faltantes com id -1; sem filtro isso vaza
    # para o JOIN com o SQLite e produz resultados fantasma.
    svc.add(_vecs(3, 8), [1, 2, 3])
    ids, scores = svc.search(_vecs(1, 8, seed=9), k=10)
    assert len(ids) == 3
    assert -1 not in ids
    assert len(scores) == 3


def test_search_on_empty_index_returns_empty(svc):
    assert svc.search(_vecs(1, 8), k=5) == ([], [])


def test_add_with_wrong_dimensionality_raises(svc):
    with pytest.raises(ValueError):
        svc.add(np.random.rand(2, 99).astype(np.float32), [1, 2])


def test_search_with_wrong_dimensionality_raises(svc):
    svc.add(_vecs(3, 8), [1, 2, 3])
    with pytest.raises(ValueError):
        svc.search(np.random.rand(1, 99).astype(np.float32), k=1)


def test_add_with_mismatched_id_count_raises(svc):
    with pytest.raises(ValueError):
        svc.add(_vecs(3, 8), [1, 2])


def test_index_survives_save_and_load(tmp_path):
    vecs, ids = _vecs(10, 8), list(range(50, 60))
    first = IndexService("traditional", 8, "IndexFlatIP", tmp_path)
    first.add(vecs, ids)
    first.save()

    second = IndexService("traditional", 8, "IndexFlatIP", tmp_path)
    assert second.load() is True
    assert second.size() == len(ids)
    assert second.search(vecs[0:1], k=1)[0] == [ids[0]]


def test_load_returns_false_when_no_index_on_disk(tmp_path):
    assert IndexService("deep", 8, "IndexFlatIP", tmp_path).load() is False


def test_disk_bytes_is_positive_after_save(svc):
    svc.add(_vecs(5, 8), [1, 2, 3, 4, 5])
    svc.save()
    assert svc.disk_bytes() > 0


@pytest.mark.parametrize("index_type", ["IndexIVFFlat", "IndexHNSWFlat"])
def test_approximate_indices_also_retrieve_identical_vector(tmp_path, index_type):
    # Índices aproximados comparados contra a verdade exata: são as variáveis
    # independentes do experimento de escalabilidade.
    vecs, ids = _vecs(200, 16, seed=3), list(range(200))
    svc = IndexService("traditional", 16, index_type, tmp_path)
    svc.add(vecs, ids)
    assert svc.search(vecs[7:8], k=1)[0] == [7]


def test_unknown_index_type_raises(tmp_path):
    with pytest.raises(ValueError):
        IndexService("traditional", 8, "IndexNaoExiste", tmp_path)
