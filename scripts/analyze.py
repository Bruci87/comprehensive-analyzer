"""Agregação estatística e figuras do experimento de desempenho (§7.6, §7.7).

Percentis, e não médias: a distribuição de latência é assimétrica e a média esconde
a cauda, que é justamente onde um sistema interativo se torna inutilizável.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

INDEPENDENT = ["n", "approach", "index_type", "k", "concurrency"]
PHASES = ["decode_ms", "extract_ms", "search_ms", "join_ms", "serialize_ms"]
PHASE_LABELS = {
    "decode_ms": "decodificação", "extract_ms": "extração", "search_ms": "busca",
    "join_ms": "metadados", "serialize_ms": "serialização",
}

# Paleta categórica validada: faixa de luminosidade, piso de croma, separação para
# daltonismo e contraste contra a superfície. Atribuída em ordem fixa, nunca ciclada.
PALETTE = ["#1f6feb", "#d97706", "#0d9488", "#9333ea", "#be123c"]
APPROACH_COLOR = {"traditional": PALETTE[1], "deep": PALETTE[0]}
APPROACH_LABEL = {"traditional": "tradicional", "deep": "profunda"}
INK, INK_DIM, GRID = "#1b1f24", "#5b636c", "#e3e6ea"

EXPECTED_FIGURES = [
    "latencia-p95-vs-n.png",
    "decomposicao-de-fases.png",
    "memoria-vs-n.png",
    "tamanho-do-indice-vs-n.png",
    "throughput-vs-concorrencia.png",
]


def provenance_warning(df: pd.DataFrame) -> str | None:
    """Devolve o aviso quando os dados não descrevem o sistema real.

    Existe porque uma figura sai do repositório sozinha: quem a lê não tem como
    saber que a pipeline profunda medida tinha pesos aleatórios, a menos que a
    própria figura diga.
    """
    problems = []
    versions = sorted(set(df.get("deep_version", pd.Series(dtype=str)).dropna()))
    if any("NOT-PRETRAINED" in str(v) for v in versions):
        problems.append(
            "a pipeline profunda foi medida com **pesos aleatórios** "
            f"({', '.join(versions)}), não com o DINOv2 pré-treinado: os tempos "
            "absolutos de extração não são os do sistema real"
        )
    transports = sorted(set(df.get("transport", pd.Series(dtype=str)).dropna()))
    if transports and transports != ["http"]:
        problems.append(
            f"transporte {transports}: medições em processo não atravessam a "
            "fronteira HTTP e não medem o RN01"
        )
    return "; ".join(problems) if problems else None


def theoretical_index_mb(n: int, dim: int) -> float:
    """Tamanho teórico de um índice exato: n vetores de `dim` floats de 4 bytes."""
    return n * dim * 4 / 1e6


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby(INDEPENDENT, sort=True)
    out = pd.DataFrame({
        "p50_ms": grouped["total_ms"].quantile(0.50),
        "p95_ms": grouped["total_ms"].quantile(0.95),
        "p99_ms": grouped["total_ms"].quantile(0.99),
        "throughput_rps": grouped["throughput_rps"].median(),
        "rss_mb": grouped["rss_mb"].median(),
        "index_disk_mb": grouped["index_disk_bytes"].median() / 1e6,
        "ingest_ms_per_image": grouped["ingest_ms_per_image"].median(),
        "n_measurements": grouped["total_ms"].size(),
    })
    for phase in PHASES:
        out[phase] = grouped[phase].median()
    return out


def _style(ax, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_title(title, color=INK, fontsize=11, fontweight="bold", loc="left", pad=12)
    ax.set_xlabel(xlabel, color=INK_DIM, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_DIM, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_DIM, labelsize=9, length=0)


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def _latency_vs_n(summary: pd.DataFrame, outdir: Path) -> None:
    index_types = sorted(summary["index_type"].unique())
    fig, axes = plt.subplots(1, len(index_types), figsize=(4.6 * len(index_types), 4.1),
                             sharey=True, squeeze=False)
    for ax, index_type in zip(axes[0], index_types):
        panel = summary[summary["index_type"] == index_type]
        for approach in sorted(panel["approach"].unique()):
            series = (panel[panel["approach"] == approach]
                      .groupby("n")["p95_ms"].median().sort_index())
            ax.plot(series.index, series.values, linewidth=2,
                    color=APPROACH_COLOR[approach], marker="o", markersize=5,
                    markeredgecolor="white", markeredgewidth=1.4, zorder=3,
                    label=APPROACH_LABEL[approach])
            # Rótulo direto no fim da linha: identidade nunca só por cor.
            ax.annotate(APPROACH_LABEL[approach], (series.index[-1], series.values[-1]),
                        textcoords="offset points", xytext=(7, 0), va="center",
                        fontsize=9, color=INK_DIM)
        # Só o primeiro painel leva rótulo no eixo y: os três partilham a escala.
        ylabel = "latência p95 (ms)" if index_type == index_types[0] else ""
        _style(ax, "imagens indexadas (N)", ylabel, index_type)
        ax.set_xlim(right=summary["n"].max() * 1.32)

    # Limite único e com folga, calculado depois de plotar tudo: com sharey, um
    # limite por painel cortaria as séries maiores que as do primeiro painel.
    ceiling = max(
        (max(line.get_ydata()) for ax in axes[0] for line in ax.get_lines()
         if len(line.get_ydata())),
        default=1.0,
    )
    for ax in axes[0]:
        ax.set_ylim(0, ceiling * 1.18)
    axes[0][0].legend(frameon=False, fontsize=9, labelcolor=INK_DIM, loc="upper left")
    fig.suptitle("Latência de consulta em função do volume indexado",
                 color=INK, fontsize=12.5, fontweight="bold", x=0.006, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(outdir / EXPECTED_FIGURES[0], dpi=150, facecolor="white")
    plt.close(fig)


def _phase_breakdown(summary: pd.DataFrame, outdir: Path) -> None:
    """A figura que sustenta ou refute a hipótese: onde o tempo realmente vai."""
    grouped = summary.groupby("approach")[PHASES].median()
    labels = [APPROACH_LABEL.get(a, a) for a in grouped.index]

    fig, ax = plt.subplots(figsize=(8.4, 2.6 + 0.5 * len(grouped)))
    left = [0.0] * len(grouped)
    for color, phase in zip(PALETTE, PHASES):
        values = grouped[phase].values
        ax.barh(labels, values, left=left, height=0.46, color=color,
                label=PHASE_LABELS[phase], zorder=3,
                edgecolor="white", linewidth=2)  # 2px de superfície entre segmentos
        left = [a + b for a, b in zip(left, values)]

    for y, total in enumerate(left):
        ax.annotate(f"{total:.1f} ms", (total, y), textcoords="offset points",
                    xytext=(8, 0), va="center", fontsize=9.5, color=INK,
                    fontweight="bold")

    _style(ax, "tempo mediano por fase (ms)", "", "Decomposição da latência de consulta")
    ax.set_xlim(right=max(left) * 1.18)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_DIM, ncols=len(PHASES),
              loc="upper center", bbox_to_anchor=(0.5, -0.22))
    _save(fig, outdir / EXPECTED_FIGURES[1])


def _memory_vs_n(summary: pd.DataFrame, outdir: Path) -> None:
    """Uma única série: o RSS é do processo servidor, não da abordagem.

    O servidor carrega os dois extratores e os dois índices no mesmo processo, então
    separar por abordagem desenharia o mesmo número duas vezes e sugeriria consumos
    distintos que não existem.
    """
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    series = summary.groupby("n")["rss_mb"].median().sort_index()
    ax.plot(series.index, series.values, linewidth=2, color=PALETTE[0], marker="o",
            markersize=5, markeredgecolor="white", markeredgewidth=1.4, zorder=3)

    ax.set_ylim(0, series.max() * 1.15)
    ax.set_xlim(right=summary["n"].max() * 1.28)

    biggest = int(summary["n"].max())
    vectors_mb = sum(
        theoretical_index_mb(biggest, dim) for dim in (768, 144)
    )
    ax.annotate(
        f"vetores indexados em N={biggest}: {vectors_mb:.1f} MB nos dois índices",
        xy=(0.5, 0.08), xycoords="axes fraction", ha="center",
        fontsize=9, color=INK_DIM,
    )
    _style(ax, "imagens indexadas (N)", "memória residente (MB)",
           "Memória do processo servidor em função do volume")
    _save(fig, outdir / EXPECTED_FIGURES[2])


def _index_size_vs_n(summary: pd.DataFrame, outdir: Path) -> None:
    approaches = sorted(summary["approach"].unique())
    fig, axes = plt.subplots(1, len(approaches), figsize=(4.8 * len(approaches), 4.1),
                             squeeze=False)
    for ax, approach in zip(axes[0], approaches):
        panel = summary[summary["approach"] == approach]
        # FlatIP e IVFFlat guardam os mesmos vetores brutos, então as linhas
        # coincidem. Traços distintos deixam a coincidência visível, em vez de
        # esconder uma série atrás da outra.
        dashes = [(None, None), (6, 2), (1, 2)]
        for color, dash, index_type in zip(PALETTE, dashes,
                                           sorted(panel["index_type"].unique())):
            series = (panel[panel["index_type"] == index_type]
                      .groupby("n")["index_disk_mb"].median().sort_index())
            line, = ax.plot(series.index, series.values, linewidth=2, color=color,
                            marker="o", markersize=5, markeredgecolor="white",
                            markeredgewidth=1.4, zorder=3, label=index_type)
            if dash[0]:
                line.set_dashes(dash)
        dims = {"deep": 768, "traditional": 144}
        ns = sorted(panel["n"].unique())
        ax.plot(ns, [theoretical_index_mb(n, dims.get(approach, 144)) for n in ns],
                linewidth=1.4, linestyle=":", color=INK, zorder=5,
                label="teórico N x dim x 4 B")
        _style(ax, "imagens indexadas (N)", "tamanho em disco (MB)",
               f"abordagem {APPROACH_LABEL.get(approach, approach)}")
        ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_DIM)
    fig.suptitle("Tamanho do índice em função do volume",
                 color=INK, fontsize=12.5, fontweight="bold", x=0.006, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(outdir / EXPECTED_FIGURES[3], dpi=150, facecolor="white")
    plt.close(fig)


def _throughput_vs_concurrency(summary: pd.DataFrame, outdir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    for approach in sorted(summary["approach"].unique()):
        series = (summary[summary["approach"] == approach]
                  .groupby("concurrency")["throughput_rps"].median().sort_index())
        ax.plot(series.index, series.values, linewidth=2, color=APPROACH_COLOR[approach],
                marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1.4,
                zorder=3, label=APPROACH_LABEL[approach])
        ax.annotate(APPROACH_LABEL[approach], (series.index[-1], series.values[-1]),
                    textcoords="offset points", xytext=(7, 0), va="center",
                    fontsize=9, color=INK_DIM)
    _style(ax, "requisições simultâneas", "throughput (req/s)",
           "Throughput sob concorrência")
    ax.set_xlim(right=summary["concurrency"].max() * 1.3)
    ax.set_ylim(bottom=0)
    ax.set_xticks(sorted(summary["concurrency"].unique()))
    _save(fig, outdir / EXPECTED_FIGURES[4])


def build_figures(df: pd.DataFrame, outdir: str | Path) -> pd.DataFrame:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    summary = summarize(df)
    summary.to_csv(outdir / "resumo.csv")
    _write_provenance(df, summary, outdir)

    flat = summary.reset_index()
    _latency_vs_n(flat, outdir)
    _phase_breakdown(flat, outdir)
    _memory_vs_n(flat, outdir)
    _index_size_vs_n(flat, outdir)
    _throughput_vs_concurrency(flat, outdir)
    return summary


def _write_provenance(df: pd.DataFrame, summary: pd.DataFrame, outdir: Path) -> None:
    warning = provenance_warning(df)
    volumes = sorted(df["n"].unique())
    reps = int(summary["n_measurements"].min()) if len(summary) else 0
    lines = [
        "# Proveniência destes resultados",
        "",
        f"- Medições: {len(df)} em {len(summary)} condições, "
        f"{reps} repetições por condição.",
        f"- Volumes indexados: {', '.join(str(v) for v in volumes)}.",
        f"- Transporte: {', '.join(sorted(set(df.get('transport', ['?']))))}.",
        f"- Descritor profundo: "
        f"{', '.join(sorted(set(df.get('deep_version', ['?']))))}.",
        "",
    ]
    if warning:
        lines += [
            "> **Estes números não descrevem o sistema em condições de uso.**",
            f"> {warning[0].upper() + warning[1:]}.",
            ">",
            "> As conclusões de *direção* seguem válidas (a razão extração/busca só",
            "> aumentaria com os pesos reais), mas nenhum valor absoluto desta pasta",
            "> deve ser citado como desempenho do sistema. Para resultados citáveis,",
            "> rode o experimento com os pesos pré-treinados e a base real.",
            "",
        ]
    (outdir / "PROVENIENCIA.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="source", default=Path("data/results.csv"), type=Path)
    parser.add_argument("--outdir", default=Path("docs/figuras"), type=Path)
    args = parser.parse_args()

    df = pd.read_csv(args.source)
    summary = build_figures(df, args.outdir)

    print(f"{len(df)} medições em {len(summary)} condições -> {args.outdir}")
    by_approach = summary.reset_index().groupby("approach")[
        ["p50_ms", "p95_ms", "p99_ms", "extract_ms", "search_ms"]
    ].median()
    print("\nmediana por abordagem (ms):")
    print(by_approach.round(2).to_string())
    ratio = by_approach["extract_ms"] / by_approach["search_ms"].replace(0, float("nan"))
    print("\nrazão extração/busca:")
    print(ratio.round(1).to_string())


if __name__ == "__main__":
    main()
