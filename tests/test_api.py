"""Testes da API (RF01-RF09, RN01, RN02, RN04, RN05, RN07)."""
import csv

import pytest
from fastapi.testclient import TestClient
from transformers import Dinov2Config, Dinov2Model

from server.extractors.baseline_deep import BaselineDeepExtractor
from server.main import create_app
from tests.conftest import img_bytes, novel_png, synthetic_asymmetric_bgr, encode_png


@pytest.fixture(scope="module")
def deep_extractor():
    model = Dinov2Model(
        Dinov2Config(hidden_size=768, num_hidden_layers=2, num_attention_heads=12,
                     intermediate_size=1536, image_size=224, patch_size=14)
    )
    return BaselineDeepExtractor(model=model)


def _client(tmp_path, deep_extractor, n_images=0, stale=False):
    app = create_app(root=tmp_path, deep_extractor=deep_extractor)
    client = TestClient(app)
    with client:
        for i in range(n_images):
            raw = encode_png(synthetic_asymmetric_bgr(96 + i * 4))
            client.post("/images", files={"image": (f"{i}.png", raw, "image/png")},
                        data={"label": f"obj{i:02d}"})
        if stale:
            app.state.ctx.repo.set_index_state("deep", "versao-antiga", 768, "IndexFlatIP", 1)
            app.state.ctx.refresh_staleness()
        yield client


@pytest.fixture()
def client(tmp_path, deep_extractor):
    yield from _client(tmp_path, deep_extractor, n_images=6)


@pytest.fixture()
def client_empty(tmp_path, deep_extractor):
    yield from _client(tmp_path, deep_extractor, n_images=0)


@pytest.fixture()
def client_stale(tmp_path, deep_extractor):
    yield from _client(tmp_path, deep_extractor, n_images=2, stale=True)


def _search(client, approach="deep", k=5, raw=None):
    return client.post(
        "/search",
        files={"image": ("q.png", raw or img_bytes(), "image/png")},
        data={"approach": approach, "k": str(k)},
    )


# --- saúde e estado ----------------------------------------------------------

def test_health_returns_ok(client):
    assert client.get("/health").json()["status"] == "ok"


def test_stats_reports_both_indices_and_faiss_version(client):
    body = client.get("/stats").json()
    assert set(body["approaches"]) == {"traditional", "deep"}
    assert body["faiss_version"]
    assert body["approaches"]["deep"]["model_id"] == "facebook/dinov2-base"
    assert body["n_images"] == 6


def test_stats_reports_index_type_and_dimensionality(client):
    approaches = client.get("/stats").json()["approaches"]
    assert approaches["deep"]["dim"] == 768
    assert approaches["traditional"]["index_type"] == "IndexFlatIP"


# --- consulta ----------------------------------------------------------------

def test_search_returns_results_ordered_by_descending_score(client):
    scores = [r["score"] for r in _search(client, k=5).json()["results"]]
    assert scores == sorted(scores, reverse=True)


def test_search_results_carry_sequential_ranks(client):
    assert [r["rank"] for r in _search(client, k=5).json()["results"]] == [1, 2, 3, 4, 5]


def test_search_honours_k_parameter(client):
    assert len(_search(client, k=3).json()["results"]) == 3


def test_search_accepts_both_approaches(client):
    for approach in ("traditional", "deep"):
        assert _search(client, approach=approach).json()["approach"] == approach


def test_search_rejects_unknown_approach(client):
    assert _search(client, approach="magica").status_code == 422


def test_search_rejects_non_positive_k(client):
    assert _search(client, k=0).status_code == 422


def test_search_with_image_outside_collection_succeeds(client):
    response = _search(client, k=3, raw=novel_png())
    assert response.status_code == 200
    assert len(response.json()["results"]) == 3


def test_search_results_identify_the_retrieved_images(client):
    first = _search(client, k=1).json()["results"][0]
    assert {"id", "filename", "label", "score", "rank", "thumb_url"} <= set(first)


def test_search_response_never_contains_feature_vectors(client):
    first = _search(client, k=3).json()["results"][0]
    assert not any(key in first for key in ("vector", "features", "embedding", "descriptor"))


def test_search_on_empty_index_returns_empty_results(client_empty):
    response = _search(client_empty)
    assert response.status_code == 200
    assert response.json()["results"] == []


def test_search_with_k_above_collection_size_returns_what_exists(client):
    assert len(_search(client, k=50).json()["results"]) == 6


def test_search_reports_elapsed_time(client):
    assert _search(client, k=3).json()["elapsed_ms"] >= 0


def test_search_with_stale_descriptor_version_returns_409(client_stale):
    # Divergência entre o descritor do índice e o do extrator carregado falha
    # explicitamente, em vez de devolver resultados silenciosamente inválidos.
    assert _search(client_stale, approach="deep").status_code == 409


def test_stale_approach_does_not_block_the_other_approach(client_stale):
    assert _search(client_stale, approach="traditional").status_code == 200


# --- ingestão ----------------------------------------------------------------

def test_upload_returns_201_with_the_new_id(client):
    response = client.post(
        "/images", files={"image": ("nova.png", novel_png(), "image/png")}
    )
    assert response.status_code == 201
    assert response.json()["created"] is True


def test_upload_of_non_image_returns_400(client):
    response = client.post(
        "/images", files={"image": ("x.pdf", b"%PDF-1.4 nada", "application/pdf")}
    )
    assert response.status_code == 400


def test_upload_over_size_limit_returns_413(client):
    big = b"\x89PNG\r\n\x1a\n" + b"\x00" * (11 << 20)
    response = client.post("/images", files={"image": ("big.png", big, "image/png")})
    assert response.status_code == 413


def test_uploaded_image_becomes_its_own_first_result(client):
    # Verificação ponta a ponta do RN07 pela fronteira HTTP.
    raw = novel_png()
    created = client.post("/images", files={"image": ("nova.png", raw, "image/png")}).json()
    first = _search(client, approach="deep", k=1, raw=raw).json()["results"][0]
    assert first["id"] == created["id"]


# --- rotas de evidência ------------------------------------------------------

def test_image_route_returns_the_original_bytes(client):
    image_id = _search(client, k=1).json()["results"][0]["id"]
    response = client.get(f"/images/{image_id}")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/")


def test_thumb_route_returns_an_image(client):
    image_id = _search(client, k=1).json()["results"][0]["id"]
    assert client.get(f"/images/{image_id}/thumb").status_code == 200


def test_unknown_image_id_returns_404(client):
    assert client.get("/images/99999").status_code == 404


def test_segmentation_route_returns_the_mask_that_fed_the_descriptors(client):
    # Evidência direta do RN04.
    image_id = _search(client, k=1).json()["results"][0]["id"]
    response = client.get(f"/images/{image_id}/segmentation")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/")


def test_descriptor_route_exposes_numeric_descriptors_per_block(client):
    # Evidência do RF09.
    image_id = _search(client, k=1).json()["results"][0]["id"]
    body = client.get(f"/images/{image_id}/descriptor").json()
    assert body["version"]
    assert "hu" in body["blocks"]
    assert len(body["blocks"]["hu"]) == 7


def test_descriptor_route_supports_the_deep_approach(client):
    image_id = _search(client, k=1).json()["results"][0]["id"]
    body = client.get(f"/images/{image_id}/descriptor?approach=deep").json()
    assert len(body["blocks"]["dinov2_cls"]) == 768


# --- instrumentação ----------------------------------------------------------

def test_metrics_middleware_records_phase_timings(client, tmp_path):
    _search(client, k=3)
    rows = list(csv.DictReader((tmp_path / "data" / "metrics.csv").open()))
    assert rows
    assert {"request_id", "route", "total_ms", "extract_ms", "search_ms"} <= set(rows[-1])


def test_metrics_phases_do_not_exceed_the_total(client, tmp_path):
    _search(client, k=3)
    row = list(csv.DictReader((tmp_path / "data" / "metrics.csv").open()))[-1]
    phases = sum(
        float(row[c]) for c in ("decode_ms", "extract_ms", "search_ms", "join_ms")
    )
    assert phases <= float(row["total_ms"]) + 1.0


# --- modo offline ------------------------------------------------------------

def test_offline_mode_reports_a_non_pretrained_descriptor(tmp_path, monkeypatch):
    """Sem acesso aos pesos, o sistema sobe e demonstra, mas /stats e o index_state
    declaram que o descritor não é pré-treinado."""
    monkeypatch.setenv("CBIR_DEEP_OFFLINE", "1")
    app = create_app(root=tmp_path)
    with TestClient(app) as client:
        deep = client.get("/stats").json()["approaches"]["deep"]
        assert "NOT-PRETRAINED" in deep["version"]


def test_index_built_offline_becomes_stale_under_pretrained_weights(
    tmp_path, monkeypatch, deep_extractor
):
    # A guarda de versão é o que impede reaproveitar, sem aviso, vetores sem
    # significado produzidos no modo offline.
    monkeypatch.setenv("CBIR_DEEP_OFFLINE", "1")
    app = create_app(root=tmp_path)
    with TestClient(app) as client:
        client.post("/images", files={"image": ("a.png", img_bytes(), "image/png")})

    monkeypatch.delenv("CBIR_DEEP_OFFLINE")
    app2 = create_app(root=tmp_path, deep_extractor=deep_extractor)
    with TestClient(app2) as client:
        assert _search(client, approach="deep").status_code == 409
