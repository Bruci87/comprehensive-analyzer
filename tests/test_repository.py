"""Testes do repositório de metadados."""
import pytest

from server.repository import Repository


@pytest.fixture()
def repo(tmp_path):
    r = Repository(tmp_path / "meta.db")
    r.init_schema()
    return r


def test_add_image_returns_created_true_on_first_insert(repo):
    _, created = repo.add_image("abc", "a.png", "a.png", None, 10, 10)
    assert created is True


def test_add_image_deduplicates_by_sha256(repo):
    id1, created1 = repo.add_image("abc", "a.png", "a.png", None, 10, 10)
    id2, created2 = repo.add_image("abc", "outro.png", "outro.png", None, 10, 10)
    assert created1 is True
    assert id2 == id1 and created2 is False


def test_get_by_ids_preserves_requested_order(repo):
    # RF05: a ordem vem do ranking do FAISS, não do SQLite.
    ids = [repo.add_image(f"h{i}", f"{i}.png", f"{i}.png", None, 1, 1)[0] for i in range(5)]
    wanted = [ids[3], ids[0], ids[4]]
    assert [r["id"] for r in repo.get_by_ids(wanted)] == wanted


def test_get_by_ids_on_empty_list_returns_empty(repo):
    assert repo.get_by_ids([]) == []


def test_get_by_ids_skips_unknown_ids(repo):
    # Um id presente no índice e ausente do banco indica estado inconsistente;
    # a consulta não deve quebrar por isso.
    real, _ = repo.add_image("h", "a.png", "a.png", None, 1, 1)
    assert [r["id"] for r in repo.get_by_ids([real, 9999])] == [real]


def test_index_state_roundtrip(repo):
    repo.set_index_state("deep", "dinov2-base-v1", 768, "IndexFlatIP", 42)
    st = repo.get_index_state("deep")
    assert (st["descriptor_version"], st["dim"], st["n_vectors"]) == ("dinov2-base-v1", 768, 42)


def test_set_index_state_overwrites_previous_state(repo):
    repo.set_index_state("deep", "v1", 768, "IndexFlatIP", 10)
    repo.set_index_state("deep", "v1", 768, "IndexFlatIP", 20)
    assert repo.get_index_state("deep")["n_vectors"] == 20


def test_get_index_state_unknown_approach_returns_none(repo):
    assert repo.get_index_state("inexistente") is None


def test_count_reflects_inserted_images(repo):
    for i in range(3):
        repo.add_image(f"h{i}", f"{i}.png", f"{i}.png", None, 1, 1)
    assert repo.count() == 3


def test_schema_survives_reopening_the_database(tmp_path):
    path = tmp_path / "meta.db"
    first = Repository(path)
    first.init_schema()
    inserted, _ = first.add_image("h", "a.png", "a.png", "obj01", 5, 5)
    second = Repository(path)
    second.init_schema()
    assert second.get_by_ids([inserted])[0]["label"] == "obj01"
