"""Regressões encontradas na revisão final do branch.

Cada teste reproduz um defeito concreto que a suíte anterior não pegava.
"""
import inspect
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from transformers import Dinov2Config, Dinov2Model

from server import config
from server.extractors.baseline_deep import BaselineDeepExtractor
from server.extractors.baseline_traditional import BaselineTraditionalExtractor
from server.index_service import IndexService
from scripts.index_collection import index_collection
from scripts.make_release import make_release
from scripts.make_synthetic_collection import make_synthetic_collection


@pytest.fixture(scope="module")
def deep_extractor():
    model = Dinov2Model(
        Dinov2Config(hidden_size=768, num_hidden_layers=2, num_attention_heads=12,
                     intermediate_size=1536, image_size=224, patch_size=14)
    )
    return BaselineDeepExtractor(model=model)


@pytest.fixture()
def src(tmp_path):
    make_synthetic_collection(tmp_path / "src", n_objects=3, n_angles=2, size=64, seed=1)
    return tmp_path / "src"


# --- 1. make_release empacotava o próprio zip dentro dele -------------------

def test_release_does_not_pack_the_output_archive_into_itself(tmp_path):
    """O comando documentado no README grava entrega.zip na raiz do repositório.
    Enumerar a raiz depois de criar o arquivo fazia o zip se ler a si mesmo: o laço
    nunca terminava e o disco enchia."""
    root = tmp_path / "repo"
    (root / "server").mkdir(parents=True)
    (root / "README.md").write_text("x" * 2000, encoding="utf-8")
    (root / "server" / "main.py").write_text("y" * 2000, encoding="utf-8")

    out = make_release(root / "entrega.zip", root=root)

    assert out.stat().st_size < 1_000_000
    with zipfile.ZipFile(out) as zf:
        assert "entrega.zip" not in zf.namelist()
        assert zf.testzip() is None


# --- 2. --fit-scaler esvaziava os índices em silêncio ----------------------

def test_refitting_the_scaler_rebuilds_the_indices_instead_of_emptying_them(
    src, tmp_path, deep_extractor
):
    """reset() apagava os índices, mas a deduplicação por sha256 impedia a
    reindexação: resultado era banco cheio, índices vazios, e toda consulta
    devolvendo 200 com lista vazia, sem erro em lugar nenhum."""
    root = tmp_path / "r"
    first = index_collection(src=src, root=root, fit_scaler=True,
                             label_from_dirname=True, deep_extractor=deep_extractor)
    assert first["ingested"] == 6

    second = index_collection(src=src, root=root, fit_scaler=True,
                              label_from_dirname=True, deep_extractor=deep_extractor)

    for approach, index in second["ctx"].indices.items():
        assert index.size() == 6, f"{approach}: índice ficou com {index.size()} vetores"
        state = second["ctx"].repo.get_index_state(approach)
        assert state["n_vectors"] == index.size()


def test_search_still_works_after_a_second_build(src, tmp_path, deep_extractor):
    root = tmp_path / "r"
    index_collection(src=src, root=root, fit_scaler=True, deep_extractor=deep_extractor)
    out = index_collection(src=src, root=root, fit_scaler=True, deep_extractor=deep_extractor)

    ctx = out["ctx"]
    image = cv2.imread(str(sorted(src.rglob("*.png"))[0]))
    for approach in config.APPROACHES:
        ids, _ = ctx.indices[approach].search(
            ctx.ingest.featurize(image, approach).reshape(1, -1), k=1
        )
        assert ids, f"{approach}: consulta devolveu vazio após a reconstrução"


# --- 3. IndexIVFFlat ficava sempre com nlist=1 -----------------------------

def test_ivf_partitions_according_to_the_collection_size(tmp_path):
    """A ingestão adiciona um vetor por chamada, então n_hint era sempre 1 e
    nlist também: o índice "aproximado" era exaustivo, idêntico ao FlatIP, e o
    nível correspondente do experimento não media aproximação nenhuma."""
    service = IndexService("traditional", 8, "IndexIVFFlat", tmp_path, n_hint=400)
    vectors = np.random.default_rng(0).random((400, 8)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    for i in range(400):
        service.add(vectors[i:i + 1], [i])

    assert service.nlist() == pytest.approx(20, abs=2)


def test_batch_ingestion_passes_the_collection_size_to_the_index(src, tmp_path,
                                                                 deep_extractor):
    out = index_collection(src=src, root=tmp_path / "r", index_type="IndexIVFFlat",
                           fit_scaler=True, deep_extractor=deep_extractor)
    assert out["ctx"].indices["traditional"].size() == 6


# --- 4. a guarda de obsolescência ignorava a dimensionalidade --------------

def test_index_of_a_different_dimensionality_is_refused_on_load(tmp_path):
    """Trocar dinov2-base por dinov2-small mantém a mesma version mas muda dim de
    768 para 384. Sem comparar dim, o FAISS morria num assert interno e a API
    devolvia 500 em vez de 409."""
    big = IndexService("deep", 768, "IndexFlatIP", tmp_path)
    vectors = np.random.default_rng(0).random((3, 768)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    big.add(vectors, [1, 2, 3])
    big.save()

    small = IndexService("deep", 384, "IndexFlatIP", tmp_path)
    assert small.load() is False
    assert small.dimension_mismatch == 768


def test_api_returns_409_when_the_index_dimensionality_differs(tmp_path, deep_extractor):
    from fastapi.testclient import TestClient
    from server.main import create_app
    from tests.conftest import img_bytes

    app = create_app(root=tmp_path, deep_extractor=deep_extractor)
    with TestClient(app) as client:
        client.post("/images", files={"image": ("a.png", img_bytes(), "image/png")})

    smaller = Dinov2Model(
        Dinov2Config(hidden_size=384, num_hidden_layers=2, num_attention_heads=6,
                     intermediate_size=768, image_size=224, patch_size=14)
    )
    app2 = create_app(root=tmp_path, deep_extractor=BaselineDeepExtractor(model=smaller))
    with TestClient(app2) as client:
        response = client.post(
            "/search", files={"image": ("q.png", img_bytes(), "image/png")},
            data={"approach": "deep", "k": "1"},
        )
        assert response.status_code == 409


# --- 5. objeto ocupando mais de metade do quadro perdia a forma inteira ----

@pytest.mark.parametrize("size", [64, 96, 128, 256, 512])
def test_large_object_keeps_its_shape_descriptors(size):
    """A inversão de polaridade acima de 50% transformava o objeto em fundo, o
    contorno externo virava a borda do quadro, a rejeição acima de 98% zerava
    tudo, e 32 das 144 dimensões — Hu, Flusser, geometria e Fourier — sumiam."""
    img = np.full((size, size, 3), 8, dtype=np.uint8)
    cv2.circle(img, (size // 2, size // 2), int(size * 0.47), (60, 180, 230), -1,
               lineType=cv2.LINE_AA)

    extractor = BaselineTraditionalExtractor()
    fraction = np.count_nonzero(extractor.segment(img)) / (size * size)
    assert 0.45 < fraction < 0.85, f"fração segmentada {fraction:.3f}"
    assert np.count_nonzero(extractor.extract(img)[0:32]) > 0


def test_large_shapes_remain_distinguishable():
    size = 512
    circle = np.full((size, size, 3), 8, dtype=np.uint8)
    cv2.circle(circle, (256, 256), 240, (60, 180, 230), -1, lineType=cv2.LINE_AA)
    square = np.full((size, size, 3), 8, dtype=np.uint8)
    cv2.rectangle(square, (30, 30), (482, 482), (60, 180, 230), -1)

    extractor = BaselineTraditionalExtractor()
    a, b = extractor.extract(circle)[0:32], extractor.extract(square)[0:32]
    assert not np.allclose(a, b, atol=1e-3)


# --- 7. endpoints async bloqueavam o event loop ----------------------------

def test_cpu_bound_endpoints_run_off_the_event_loop():
    """Declarados async, decode, extração, busca e SQLite bloqueavam o event loop,
    e a concorrência não produzia paralelismo nenhum. Endpoints síncronos vão para
    o threadpool, onde OpenCV, torch e FAISS liberam o GIL."""
    from server.main import create_app

    app = create_app(root=Path("/tmp/naoexiste-cbir"))
    by_path = {}
    for route in app.routes:
        if hasattr(route, "endpoint") and hasattr(route, "path"):
            by_path.setdefault(route.path, route.endpoint)

    for path in ("/search", "/images"):
        assert not inspect.iscoroutinefunction(by_path[path]), f"{path} ainda é async"


# --- 8. embeddings do DINOv2 eram branqueados pela coleção -----------------

def test_deep_embeddings_are_not_whitened_by_collection_statistics(src, tmp_path,
                                                                   deep_extractor):
    """_fit_scalers iterava sobre todos os extratores, então o scaler profundo
    ganhava média e desvio por dimensão. A pipeline deixava de ser cosseno sobre o
    token CLS, como README e especificação afirmam, e passava a depender da coleção."""
    out = index_collection(src=src, root=tmp_path / "r", fit_scaler=True,
                           deep_extractor=deep_extractor)
    scaler = out["ctx"].scalers["deep"]
    assert np.allclose(scaler["mean"], 0.0)
    assert np.allclose(scaler["std"], 1.0)


def test_traditional_scaler_is_still_fitted(src, tmp_path, deep_extractor):
    out = index_collection(src=src, root=tmp_path / "r", fit_scaler=True,
                           deep_extractor=deep_extractor)
    scaler = out["ctx"].scalers["traditional"]
    assert not np.allclose(scaler["mean"], 0.0)


# --- 10. pré-processamento divergia do processador oficial do DINOv2 -------

def test_preprocessing_preserves_aspect_ratio_like_the_official_processor(deep_extractor):
    """O redimensionamento direto para 224x224 achatava a proporção; o processador
    oficial redimensiona o menor lado e recorta o centro. Uma foto de celular
    chegava deformada ao modelo, fora da distribuição dos pesos."""
    wide = np.zeros((100, 400, 3), dtype=np.uint8)
    cv2.circle(wide, (200, 50), 40, (255, 255, 255), -1)

    tensor = deep_extractor.preprocess(wide)
    assert tuple(tensor.shape) == (1, 3, 224, 224)

    # O círculo continua circular: altura e largura da região clara batem.
    arr = tensor[0].mean(axis=0).numpy()
    bright = arr > (arr.min() + 0.6 * (arr.max() - arr.min()))
    rows = np.flatnonzero(bright.any(axis=1))
    cols = np.flatnonzero(bright.any(axis=0))
    height, width = rows[-1] - rows[0] + 1, cols[-1] - cols[0] + 1
    assert abs(height - width) <= 0.18 * max(height, width), \
        f"círculo deformado: {height}x{width}"


# --- menor: ranks com buracos quando o banco e o índice divergem -----------

def test_ranks_are_sequential_even_when_the_database_lost_a_row(tmp_path, deep_extractor):
    from fastapi.testclient import TestClient
    from server.main import create_app
    from tests.conftest import img_bytes, novel_png, synthetic_asymmetric_bgr, encode_png

    app = create_app(root=tmp_path, deep_extractor=deep_extractor)
    with TestClient(app) as client:
        for i in range(4):
            client.post("/images", files={
                "image": (f"{i}.png", encode_png(synthetic_asymmetric_bgr(96 + i * 6)),
                          "image/png")})
        ctx = app.state.ctx
        with ctx.repo._connect() as conn:
            conn.execute("DELETE FROM images WHERE id = (SELECT MIN(id) FROM images)")

        body = client.post("/search", files={"image": ("q.png", novel_png(), "image/png")},
                           data={"approach": "deep", "k": "4"}).json()
        ranks = [r["rank"] for r in body["results"]]
        assert ranks == list(range(1, len(ranks) + 1)), ranks


# --- 6. figuras nao declaravam que vieram do modo offline ------------------

def test_experiment_records_the_deep_descriptor_version(src, tmp_path, deep_extractor):
    """As figuras entregues foram produzidas com pesos aleatorios, o modo que o
    proprio projeto declara que nunca deve produzir resultados, e nada no CSV nem
    nas figuras dizia isso. A proveniencia tem de viajar com os dados."""
    import csv as _csv
    from scripts.run_experiment import run_experiment

    out = tmp_path / "r.csv"
    run_experiment(src=src, out=out, root=tmp_path / "run", deep_extractor=deep_extractor,
                   volumes=[4], approaches=["deep"], index_types=["IndexFlatIP"],
                   ks=[1], concurrencies=[1], reps=1, warmup=0, seed=1, transport="asgi")
    rows = list(_csv.DictReader(out.open()))
    assert rows[0]["deep_version"]


def test_analysis_flags_results_that_came_from_unpretrained_weights(tmp_path):
    import pandas as pd
    from scripts.analyze import provenance_warning

    fake = pd.DataFrame({"deep_version": ["dinov2-random-NOT-PRETRAINED"] * 3,
                         "transport": ["http"] * 3, "n": [1, 2, 3]})
    assert provenance_warning(fake)
    real = pd.DataFrame({"deep_version": ["dinov2-base-v1"] * 3,
                         "transport": ["http"] * 3, "n": [1, 2, 3]})
    assert provenance_warning(real) is None


def test_analysis_writes_a_provenance_file(tmp_path):
    import pandas as pd
    from scripts.analyze import build_figures
    from tests.test_analyze import INDEPENDENT

    rows = []
    for n in (10, 20):
        for rep in range(3):
            rows.append({"n": n, "approach": "deep", "index_type": "IndexFlatIP",
                         "k": 1, "concurrency": 1, "rep": rep, "decode_ms": 0.4,
                         "extract_ms": 40.0, "search_ms": 0.05, "join_ms": 0.2,
                         "serialize_ms": 0.1, "total_ms": 41.0, "throughput_rps": 20.0,
                         "rss_mb": 900.0, "index_disk_bytes": n * 768 * 4,
                         "ingest_ms_per_image": 50.0, "query_sha256": "a",
                         "request_id": "r", "n_results": 1, "transport": "http",
                         "deep_version": "dinov2-random-NOT-PRETRAINED"})
    build_figures(pd.DataFrame(rows), tmp_path)
    note = (tmp_path / "PROVENIENCIA.md").read_text(encoding="utf-8")
    assert "NOT-PRETRAINED" in note
    assert "10" in note and "20" in note


def test_memory_figure_plots_one_series_because_rss_is_per_process(tmp_path):
    """O RSS e do processo servidor, nao da abordagem: as duas series eram o mesmo
    numero sobreposto, com os rotulos diretos se atropelando e sugerindo que as
    abordagens tem consumos distintos."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from scripts.analyze import _memory_vs_n

    rows = [{"n": n, "approach": a, "rss_mb": 1000.0 + n * 0.001,
             "index_disk_mb": 1.0, "concurrency": 1}
            for n in (60, 480) for a in ("deep", "traditional")]
    flat = pd.DataFrame(rows)

    captured = []
    original = plt.subplots

    def spy(*args, **kwargs):
        fig, ax = original(*args, **kwargs)
        captured.append(ax)
        return fig, ax

    plt.subplots = spy
    try:
        _memory_vs_n(flat, tmp_path)
    finally:
        plt.subplots = original

    assert len(captured[0].get_lines()) == 1, "uma linha por abordagem sobrepõe o mesmo dado"
