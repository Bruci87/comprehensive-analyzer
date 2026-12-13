"""Testes da ingestão em lote."""
import cv2
import pytest
from transformers import Dinov2Config, Dinov2Model

from server import config
from server.extractors.baseline_deep import BaselineDeepExtractor
from scripts.index_collection import index_collection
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
    make_synthetic_collection(tmp_path / "src", n_objects=4, n_angles=3, size=64, seed=1)
    return tmp_path / "src"


def _run(src, root, deep_extractor, **kwargs):
    return index_collection(src=src, root=root, deep_extractor=deep_extractor, **kwargs)


def test_ingests_every_image_in_directory(src, tmp_path, deep_extractor):
    assert _run(src, tmp_path / "r", deep_extractor)["ingested"] == 12


def test_limit_and_seed_produce_deterministic_subsample(src, tmp_path, deep_extractor):
    # Variável controlada do experimento: cada nível de N tem de ser reproduzível.
    a = _run(src, tmp_path / "a", deep_extractor, limit=5, seed=42)["sha256s"]
    b = _run(src, tmp_path / "b", deep_extractor, limit=5, seed=42)["sha256s"]
    assert a == b
    assert len(a) == 5


def test_different_seeds_select_different_subsamples(src, tmp_path, deep_extractor):
    a = _run(src, tmp_path / "a", deep_extractor, limit=5, seed=1)["sha256s"]
    b = _run(src, tmp_path / "b", deep_extractor, limit=5, seed=2)["sha256s"]
    assert a != b


def test_label_from_dirname_records_the_parent_directory(src, tmp_path, deep_extractor):
    out = _run(src, tmp_path / "r", deep_extractor, label_from_dirname=True)
    labels = {row["label"] for row in out["repo"].get_by_ids(out["ids"])}
    assert labels == {"obj01", "obj02", "obj03", "obj04"}


def test_label_from_dirname_qualifies_the_filename(src, tmp_path, deep_extractor):
    # Sem isso, todo objeto tem arquivos "000.png" e o ranking fica ilegível (RF07).
    out = _run(src, tmp_path / "r", deep_extractor, label_from_dirname=True)
    names = {row["filename"] for row in out["repo"].get_by_ids(out["ids"])}
    assert all("/" in name for name in names)


def test_without_label_option_no_label_is_recorded(src, tmp_path, deep_extractor):
    out = _run(src, tmp_path / "r", deep_extractor)
    assert all(row["label"] is None for row in out["repo"].get_by_ids(out["ids"]))


def test_fit_scaler_writes_a_scaler_file_per_approach(src, tmp_path, deep_extractor):
    root = tmp_path / "r"
    _run(src, root, deep_extractor, fit_scaler=True)
    for approach in config.APPROACHES:
        assert (root / "data" / "index" / f"{approach}.scaler.json").exists()


def test_fit_scaler_also_writes_the_block_map(src, tmp_path, deep_extractor):
    # blocks.json é o que permite ablação sem reextrair a coleção (RF09).
    root = tmp_path / "r"
    _run(src, root, deep_extractor, fit_scaler=True)
    assert (root / "data" / "index" / "traditional.blocks.json").exists()


def test_fitted_scaler_still_retrieves_each_image_as_its_own_first_result(
    src, tmp_path, deep_extractor
):
    # Ajustar o scaler não pode quebrar a consistência entre indexação e consulta.
    out = _run(src, tmp_path / "r", deep_extractor, fit_scaler=True)
    ctx = out["ctx"]
    path = sorted(src.rglob("*.png"))[3]
    image = cv2.imread(str(path))
    for approach in config.APPROACHES:
        query = ctx.ingest.featurize(image, approach)
        ids, scores = ctx.indices[approach].search(query.reshape(1, -1), k=1)
        assert len(ids) == 1
        assert scores[0] > 0.999, f"{approach}: escore {scores[0]:.4f}"


def test_unreadable_file_is_skipped_and_reported(src, tmp_path, deep_extractor):
    (src / "obj01" / "quebrado.png").write_bytes(b"nao sou uma imagem")
    out = _run(src, tmp_path / "r", deep_extractor)
    assert out["skipped"] == 1
    assert out["ingested"] == 12


def test_indices_are_persisted_to_disk(src, tmp_path, deep_extractor):
    root = tmp_path / "r"
    _run(src, root, deep_extractor)
    for approach in config.APPROACHES:
        assert (root / "data" / "index" / f"{approach}.faiss").exists()


def test_index_sizes_match_the_number_of_ingested_images(src, tmp_path, deep_extractor):
    out = _run(src, tmp_path / "r", deep_extractor)
    for index in out["ctx"].indices.values():
        assert index.size() == out["ingested"]
