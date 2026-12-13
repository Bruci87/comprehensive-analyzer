"""Testes do harness de desempenho e escalabilidade (§7 da arquitetura)."""
import csv

import pytest
from transformers import Dinov2Config, Dinov2Model

from server.extractors.baseline_deep import BaselineDeepExtractor
from scripts.make_synthetic_collection import make_synthetic_collection
from scripts.run_experiment import REQUIRED_COLUMNS, build_conditions, run_experiment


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


@pytest.fixture()
def result(src, tmp_path, deep_extractor):
    out = tmp_path / "results.csv"
    summary = run_experiment(
        src=src, out=out, root=tmp_path / "run", deep_extractor=deep_extractor,
        volumes=[4, 8], approaches=["traditional"], index_types=["IndexFlatIP"],
        ks=[1, 5], concurrencies=[1], reps=3, warmup=2, seed=7, transport="asgi",
    )
    with out.open() as handle:
        rows = list(csv.DictReader(handle))
    return summary, rows


def test_csv_has_every_required_column(result):
    _, rows = result
    assert REQUIRED_COLUMNS <= set(rows[0])


def test_one_row_per_condition_and_repetition(result):
    summary, rows = result
    # 2 volumes x 1 abordagem x 1 índice x 2 valores de k x 1 concorrência x 3 repetições
    assert len(rows) == 12
    assert summary["n_conditions"] == 4


def test_warmup_repetitions_are_excluded_from_the_output(result):
    _, rows = result
    # As repetições de aquecimento descartam a inicialização tardia do PyTorch,
    # que de outro modo apareceria como outlier na primeira medição.
    assert {int(r["rep"]) for r in rows} == {0, 1, 2}


def test_condition_order_is_randomised_with_a_recorded_seed(src, tmp_path, deep_extractor):
    def order(seed):
        return run_experiment(
            src=src, out=tmp_path / f"r{seed}.csv", root=tmp_path / f"root{seed}",
            deep_extractor=deep_extractor, volumes=[4, 8],
            approaches=["traditional"], index_types=["IndexFlatIP"], ks=[1, 5],
            concurrencies=[1], reps=1, warmup=0, seed=seed, transport="asgi",
        )["order"]

    assert order(1) != order(2)
    assert order(1) == order(1)


def test_the_same_query_image_is_used_across_every_condition(result):
    _, rows = result
    assert len({r["query_sha256"] for r in rows}) == 1


def test_phase_timings_do_not_exceed_the_total(result):
    _, rows = result
    for row in rows:
        phases = sum(float(row[c]) for c in
                     ("decode_ms", "extract_ms", "search_ms", "join_ms", "serialize_ms"))
        assert phases <= float(row["total_ms"]) + 1.0


def test_every_requested_volume_appears_in_the_output(result):
    _, rows = result
    assert {int(r["n"]) for r in rows} == {4, 8}


def test_memory_and_index_size_are_recorded(result):
    _, rows = result
    assert all(float(r["rss_mb"]) > 0 for r in rows)
    assert all(float(r["index_disk_bytes"]) > 0 for r in rows)


def test_build_conditions_covers_the_full_grid():
    conditions = build_conditions([100, 500], ["traditional", "deep"],
                                  ["IndexFlatIP", "IndexHNSWFlat"], [1, 10], [1, 4])
    assert len(conditions) == 2 * 2 * 2 * 2 * 2


def test_ingestion_cost_is_recorded_per_volume(result):
    _, rows = result
    by_volume = {int(r["n"]): float(r["ingest_ms_per_image"]) for r in rows}
    assert all(v > 0 for v in by_volume.values())


def test_transport_is_recorded_in_every_row(result):
    # Resultados colhidos em processo não medem a fronteira HTTP e não podem ser
    # confundidos com os do experimento real.
    _, rows = result
    assert {r["transport"] for r in rows} == {"asgi"}
