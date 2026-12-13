"""Testes do contrato de extração e da normalização por blocos (RN06, RN07)."""
import numpy as np
import pytest

from server.extractors.base import (
    BlockSpec,
    apply_scaler,
    fit_scaler,
    l2_normalize,
    load_scaler,
    save_scaler,
)


def _vectors(n=20, d=6):
    return np.random.default_rng(0).random((n, d)).astype(np.float32)


def test_l2_normalize_produces_unit_norm():
    v = np.array([3.0, 4.0], dtype=np.float32)
    assert np.isclose(np.linalg.norm(l2_normalize(v)), 1.0)


def test_l2_normalize_handles_zero_vector():
    # Vetor nulo ocorre quando a segmentação falha; não pode produzir NaN.
    out = l2_normalize(np.zeros(5, dtype=np.float32))
    assert not np.isnan(out).any()


def test_apply_scaler_output_is_float32_and_unit_norm():
    blocks = [BlockSpec("a", 0, 2, 1.0), BlockSpec("b", 2, 6, 1.0)]
    vectors = _vectors()
    scaler = fit_scaler(vectors, blocks)
    out = apply_scaler(vectors[0], scaler)
    assert out.dtype == np.float32
    assert np.isclose(np.linalg.norm(out), 1.0)


def test_block_weight_zero_removes_block_contribution():
    # Sustenta a ablação exigida pelo anti-objetivo A3.
    blocks = [BlockSpec("a", 0, 2, 1.0), BlockSpec("b", 2, 6, 0.0)]
    vectors = _vectors()
    scaler = fit_scaler(vectors, blocks)
    out = apply_scaler(vectors[0], scaler)
    assert np.allclose(out[2:6], 0.0)


def test_apply_scaler_is_deterministic():
    blocks = [BlockSpec("a", 0, 6, 1.0)]
    vectors = _vectors()
    scaler = fit_scaler(vectors, blocks)
    assert np.array_equal(apply_scaler(vectors[0], scaler), apply_scaler(vectors[0], scaler))


def test_scaler_survives_roundtrip(tmp_path):
    # RN07: os parâmetros de normalização são artefato do índice.
    blocks = [BlockSpec("a", 0, 6, 1.0)]
    vectors = _vectors()
    scaler = fit_scaler(vectors, blocks)
    save_scaler(scaler, tmp_path / "s.json")
    before = apply_scaler(vectors[3], scaler)
    after = apply_scaler(vectors[3], load_scaler(tmp_path / "s.json"))
    assert np.allclose(before, after)


def test_fit_scaler_rejects_blocks_that_do_not_cover_the_dimensionality():
    # Um mapa de blocos incompleto deixaria dimensões sem normalizar, em silêncio.
    with pytest.raises(ValueError):
        fit_scaler(_vectors(), [BlockSpec("a", 0, 4, 1.0)])


def test_apply_scaler_rejects_vector_of_wrong_dimensionality():
    scaler = fit_scaler(_vectors(), [BlockSpec("a", 0, 6, 1.0)])
    with pytest.raises(ValueError):
        apply_scaler(np.zeros(99, dtype=np.float32), scaler)


def test_constant_dimension_does_not_produce_nan():
    # Desvio zero numa dimensão: acontece quando um descritor é constante na coleção.
    vectors = _vectors()
    vectors[:, 2] = 0.5
    scaler = fit_scaler(vectors, [BlockSpec("a", 0, 6, 1.0)])
    assert not np.isnan(apply_scaler(vectors[0], scaler)).any()
