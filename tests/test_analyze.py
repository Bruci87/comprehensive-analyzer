"""Testes da agregação estatística e das figuras do experimento."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from scripts.analyze import (
    EXPECTED_FIGURES,
    build_figures,
    summarize,
    theoretical_index_mb,
)

INDEPENDENT = ["n", "approach", "index_type", "k", "concurrency"]


@pytest.fixture()
def df():
    rng = np.random.default_rng(0)
    rows = []
    for n in (100, 500):
        for approach in ("traditional", "deep"):
            for index_type in ("IndexFlatIP", "IndexHNSWFlat"):
                for k in (1, 10):
                    for concurrency in (1, 4):
                        for rep in range(12):
                            extract = 40.0 if approach == "deep" else 6.0
                            rows.append({
                                "n": n, "approach": approach, "index_type": index_type,
                                "k": k, "concurrency": concurrency, "rep": rep,
                                "decode_ms": 0.4, "extract_ms": extract + rng.normal(0, 1),
                                "search_ms": 0.05, "join_ms": 0.2, "serialize_ms": 0.1,
                                "total_ms": extract + 1.0 + rng.normal(0, 1),
                                "throughput_rps": concurrency * 20.0,
                                "rss_mb": 300.0 + n * 0.01,
                                "index_disk_bytes": n * (768 if approach == "deep" else 144) * 4,
                                "ingest_ms_per_image": 50.0,
                                "query_sha256": "abc", "request_id": f"r{rep}",
                                "n_results": k, "transport": "http",
                            })
    return pd.DataFrame(rows)


def test_summarize_computes_percentiles_per_condition(df):
    out = summarize(df)
    assert {"p50_ms", "p95_ms", "p99_ms"} <= set(out.columns)
    assert (out["p95_ms"] >= out["p50_ms"]).all()
    assert (out["p99_ms"] >= out["p95_ms"]).all()


def test_summarize_groups_by_every_independent_variable(df):
    assert set(summarize(df).index.names) == set(INDEPENDENT)


def test_summarize_produces_one_row_per_condition(df):
    assert len(summarize(df)) == df.groupby(INDEPENDENT).ngroups


def test_summarize_reports_memory_and_index_size(df):
    out = summarize(df)
    assert {"rss_mb", "index_disk_mb", "throughput_rps"} <= set(out.columns)


def test_summarize_converts_index_size_to_megabytes(df):
    out = summarize(df).reset_index()
    deep = out[(out["approach"] == "deep") & (out["n"] == 500)].iloc[0]
    assert deep["index_disk_mb"] == pytest.approx(500 * 768 * 4 / 1e6)


def test_theoretical_index_size_matches_the_vector_arithmetic():
    assert theoretical_index_mb(1000, 768) == pytest.approx(1000 * 768 * 4 / 1e6)


def test_phase_breakdown_identifies_extraction_as_the_dominant_phase(df):
    # A figura da decomposição existe para sustentar ou refutar a hipótese §7.1.
    out = summarize(df).reset_index()
    deep = out[out["approach"] == "deep"]
    assert (deep["extract_ms"] > 10 * deep["search_ms"]).all()


def test_every_expected_figure_is_written(df, tmp_path):
    build_figures(df, tmp_path)
    for name in EXPECTED_FIGURES:
        path = tmp_path / name
        assert path.exists(), name
        assert path.stat().st_size > 5000, f"{name} parece vazia"


def test_build_figures_also_writes_the_summary_table(df, tmp_path):
    build_figures(df, tmp_path)
    assert (tmp_path / "resumo.csv").exists()


def test_summarize_tolerates_a_single_repetition(df):
    # Uma grade reduzida não pode quebrar a análise.
    single = df[df["rep"] == 0]
    assert len(summarize(single)) == single.groupby(INDEPENDENT).ngroups


def test_no_data_point_falls_outside_the_axes(df):
    # Painéis com escala compartilhada cortam series maiores que a do primeiro painel:
    # o gráfico fica bonito e mente, escondendo o pior caso.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.analyze import _latency_vs_n

    flat = summarize(df).reset_index()
    # força um painel com valores muito maiores que o outro
    mask = flat["index_type"] == "IndexHNSWFlat"
    flat.loc[mask, "p95_ms"] = flat.loc[mask, "p95_ms"] * 8

    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        _latency_vs_n(flat, Path(tmp))
    for fig_num in plt.get_fignums():
        plt.close(fig_num)

    # redesenha capturando os eixos
    figs = []
    original = plt.subplots

    def spy(*args, **kwargs):
        fig, axes = original(*args, **kwargs)
        figs.append((fig, axes))
        return fig, axes

    plt.subplots = spy
    try:
        with tempfile.TemporaryDirectory() as tmp:
            _latency_vs_n(flat, Path(tmp))
    finally:
        plt.subplots = original

    fig, axes = figs[0]
    for ax in axes.ravel():
        low, high = ax.get_ylim()
        for line in ax.get_lines():
            ydata = line.get_ydata()
            assert all(low <= y <= high for y in ydata), \
                f"{ax.get_title()}: dado fora dos limites {low:.1f}..{high:.1f}"
