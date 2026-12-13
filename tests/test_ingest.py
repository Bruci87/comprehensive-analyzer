"""Testes do pipeline de ingestão compartilhado entre API e CLI."""
import numpy as np
import pytest
from transformers import Dinov2Config, Dinov2Model

from server.extractors.base import identity_scaler
from server.extractors.baseline_deep import BaselineDeepExtractor
from server.extractors.baseline_traditional import BaselineTraditionalExtractor
from server.index_service import IndexService
from server.ingest import IngestService, decode_image
from server.repository import Repository
from tests.conftest import encode_png, img_bytes, novel_png, synthetic_object_bgr


@pytest.fixture(scope="module")
def deep_extractor():
    model = Dinov2Model(
        Dinov2Config(hidden_size=768, num_hidden_layers=2, num_attention_heads=12,
                     intermediate_size=1536, image_size=224, patch_size=14)
    )
    return BaselineDeepExtractor(model=model)


@pytest.fixture()
def svc(tmp_path, deep_extractor):
    repo = Repository(tmp_path / "meta.db")
    repo.init_schema()
    extractors = {"traditional": BaselineTraditionalExtractor(), "deep": deep_extractor}
    indices = {
        name: IndexService(name, e.dim, "IndexFlatIP", tmp_path / "index")
        for name, e in extractors.items()
    }
    scalers = {name: identity_scaler(e.dim, e.blocks) for name, e in extractors.items()}
    return IngestService(
        repo=repo, indices=indices, extractors=extractors, scalers=scalers,
        collection_dir=tmp_path / "collection", thumbs_dir=tmp_path / "thumbs",
    )


# --- decodificação -----------------------------------------------------------

def test_decode_rejects_non_image_bytes():
    with pytest.raises(ValueError):
        decode_image(b"%PDF-1.4 nao sou imagem")


def test_decode_rejects_empty_bytes():
    with pytest.raises(ValueError):
        decode_image(b"")


def test_decode_converts_grayscale_to_three_channels():
    png = encode_png(np.full((20, 20), 90, dtype=np.uint8))
    assert decode_image(png).shape == (20, 20, 3)


def test_decode_converts_rgba_to_three_channels():
    png = encode_png(np.full((20, 20, 4), 200, dtype=np.uint8))
    assert decode_image(png).shape == (20, 20, 3)


def test_decode_keeps_bgr_images_unchanged():
    original = synthetic_object_bgr(32)
    assert np.array_equal(decode_image(encode_png(original)), original)


# --- ingestão ----------------------------------------------------------------

def test_ingest_indexes_into_every_approach(svc):
    out = svc.ingest_bytes(img_bytes(), "a.png")
    assert set(out["indexed"]) == {"traditional", "deep"}


def test_ingest_same_bytes_twice_does_not_duplicate(svc):
    first = svc.ingest_bytes(img_bytes(), "a.png")
    second = svc.ingest_bytes(img_bytes(), "b.png")
    assert second["id"] == first["id"]
    assert second["created"] is False


def test_ingest_duplicate_does_not_grow_the_indices(svc):
    svc.ingest_bytes(img_bytes(), "a.png")
    sizes = {n: i.size() for n, i in svc.indices.items()}
    svc.ingest_bytes(img_bytes(), "b.png")
    assert {n: i.size() for n, i in svc.indices.items()} == sizes


def test_ingest_writes_original_and_thumbnail(svc):
    out = svc.ingest_bytes(img_bytes(), "a.png")
    assert (svc.collection_dir / f"{out['sha256']}.png").exists()
    assert (svc.thumbs_dir / f"{out['sha256']}.jpg").exists()


def test_ingest_records_the_label(svc):
    out = svc.ingest_bytes(img_bytes(), "a.png", label="obj01")
    assert svc.repo.get_by_ids([out["id"]])[0]["label"] == "obj01"


def test_ingest_updates_index_state_for_every_approach(svc):
    svc.ingest_bytes(img_bytes(), "a.png")
    for approach, extractor in svc.extractors.items():
        state = svc.repo.get_index_state(approach)
        assert state["descriptor_version"] == extractor.version
        assert state["dim"] == extractor.dim
        assert state["n_vectors"] == 1


# --- consistência entre indexação e consulta (RN07) --------------------------

def test_ingested_image_is_its_own_top_result_in_both_approaches(svc):
    """O teste central do sistema. Se uma imagem indexada não é o resultado número 1
    da própria consulta, a indexação e a consulta divergiram, e o sistema devolve
    listas ordenadas e plausíveis porém erradas."""
    raw = img_bytes()
    out = svc.ingest_bytes(raw, "a.png")
    for approach in ("traditional", "deep"):
        q = svc.featurize(decode_image(raw), approach)
        ids, scores = svc.indices[approach].search(q.reshape(1, -1), k=1)
        assert ids == [out["id"]], f"abordagem {approach}"
        assert np.isclose(scores[0], 1.0, atol=1e-4), f"abordagem {approach}"


def test_featurize_output_is_unit_norm_float32(svc):
    for approach in ("traditional", "deep"):
        q = svc.featurize(decode_image(img_bytes()), approach)
        assert q.dtype == np.float32
        assert np.isclose(np.linalg.norm(q), 1.0)


def test_featurize_is_deterministic(svc):
    img = decode_image(img_bytes())
    assert np.array_equal(svc.featurize(img, "traditional"), svc.featurize(img, "traditional"))


def test_featurize_rejects_unknown_approach(svc):
    with pytest.raises(KeyError):
        svc.featurize(decode_image(img_bytes()), "magica")


def test_query_outside_the_collection_retrieves_the_closest_indexed_image(svc):
    # RF08: o caminho de código da consulta é o mesmo, indexada ou não.
    svc.ingest_bytes(img_bytes(), "a.png")
    q = svc.featurize(decode_image(novel_png()), "deep")
    ids, _ = svc.indices["deep"].search(q.reshape(1, -1), k=1)
    assert len(ids) == 1


def test_thumbnail_respects_the_maximum_side(svc):
    from server import config

    out = svc.ingest_bytes(encode_png(synthetic_object_bgr(512)), "big.png")
    import cv2

    thumb = cv2.imread(str(svc.thumbs_dir / f"{out['sha256']}.jpg"))
    assert max(thumb.shape[:2]) == config.THUMB_MAX_SIDE
