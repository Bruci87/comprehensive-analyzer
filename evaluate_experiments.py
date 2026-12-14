"""Pipeline automatizado de experimentos e métricas de Recuperação de Informação.

Executa validação leave-one-out sobre a base indexada comparando:
- DINOv2: Similaridade de Cosseno vs. Distância L2 (bruta e normalizada);
- Abordagem Tradicional: Similaridade de Cosseno vs. Distância L2;
- Estruturas FAISS (opcional): IndexFlatIP vs. IndexIVFFlat vs. IndexHNSWFlat.

Gera CSVs de métricas (Precision@k, Recall@k, mAP, latência), gráficos matplotlib
e log estruturado dos piores erros de recuperação (falsos positivos no Top-5).
"""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from retrieval_engine import ImageRetrievalEngine, _prepare_matrix

ROOT = Path(__file__).resolve().parent
KS = (1, 3, 5, 10)


@dataclass(frozen=True)
class ExperimentCondition:
    name: str
    display_name: str
    approach: str
    metric: str
    normalize_l2: bool
    index_type: str = "flat"
    nprobe: int | None = None
    ef_search: int = 64
    is_ann: bool = False


def precision_at_k(relevances: list[bool], k: int) -> float:
    if k <= 0:
        raise ValueError(f"k deve ser positivo, recebido {k}.")
    top = relevances[:k]
    return float(sum(top)) / float(k)


def recall_at_k(relevances: list[bool], k: int, total_relevant: int) -> float:
    if total_relevant <= 0:
        return 0.0
    top = relevances[:k]
    return float(sum(top)) / float(total_relevant)


def average_precision(relevances: list[bool], total_relevant: int) -> float:
    if total_relevant <= 0:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, is_rel in enumerate(relevances, start=1):
        if is_rel:
            hits += 1
            precision_sum += hits / float(rank)
    return precision_sum / float(total_relevant)


def average_precision_at_k(relevances: list[bool], k: int, total_relevant: int) -> float:
    denom = min(total_relevant, k)
    if denom <= 0:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, is_rel in enumerate(relevances[:k], start=1):
        if is_rel:
            hits += 1
            precision_sum += hits / float(rank)
    return precision_sum / float(denom)


def default_conditions(include_ann: bool = True) -> list[ExperimentCondition]:
    conditions = [
        ExperimentCondition(
            name="deep_cosine_flat",
            display_name="DINOv2 (Cosseno)",
            approach="deep",
            metric="cosine",
            normalize_l2=True,
            index_type="flat",
        ),
        ExperimentCondition(
            name="deep_l2_raw_flat",
            display_name="DINOv2 (L2 Bruto)",
            approach="deep",
            metric="l2",
            normalize_l2=False,
            index_type="flat",
        ),
        ExperimentCondition(
            name="deep_l2_norm_flat",
            display_name="DINOv2 (L2 Norm.)",
            approach="deep",
            metric="l2",
            normalize_l2=True,
            index_type="flat",
        ),
        ExperimentCondition(
            name="traditional_cosine_flat",
            display_name="Tradicional (Cosseno)",
            approach="traditional",
            metric="cosine",
            normalize_l2=True,
            index_type="flat",
        ),
        ExperimentCondition(
            name="traditional_l2_flat",
            display_name="Tradicional (L2)",
            approach="traditional",
            metric="l2",
            normalize_l2=False,
            index_type="flat",
        ),
    ]
    if include_ann:
        conditions.extend(
            [
                ExperimentCondition(
                    name="deep_cosine_ivf_nprobe1",
                    display_name="DINOv2 IVF (nprobe=1)",
                    approach="deep",
                    metric="cosine",
                    normalize_l2=True,
                    index_type="ivf",
                    nprobe=1,
                    is_ann=True,
                ),
                ExperimentCondition(
                    name="deep_cosine_ivf_nprobe4",
                    display_name="DINOv2 IVF (nprobe=4)",
                    approach="deep",
                    metric="cosine",
                    normalize_l2=True,
                    index_type="ivf",
                    nprobe=4,
                    is_ann=True,
                ),
                ExperimentCondition(
                    name="deep_cosine_ivf_nprobe16",
                    display_name="DINOv2 IVF (nprobe=16)",
                    approach="deep",
                    metric="cosine",
                    normalize_l2=True,
                    index_type="ivf",
                    nprobe=16,
                    is_ann=True,
                ),
                ExperimentCondition(
                    name="deep_cosine_hnsw_ef16",
                    display_name="DINOv2 HNSW (ef=16)",
                    approach="deep",
                    metric="cosine",
                    normalize_l2=True,
                    index_type="hnsw",
                    ef_search=16,
                    is_ann=True,
                ),
                ExperimentCondition(
                    name="deep_cosine_hnsw_ef64",
                    display_name="DINOv2 HNSW (ef=64)",
                    approach="deep",
                    metric="cosine",
                    normalize_l2=True,
                    index_type="hnsw",
                    ef_search=64,
                    is_ann=True,
                ),
            ]
        )
    return conditions


def _measure_index_disk_kb(engine: ImageRetrievalEngine, approach: str) -> float:
    with tempfile.TemporaryDirectory() as tmp:
        saved = engine.save_index(tmp)
        return float(saved[approach].stat().st_size) / 1024.0


def evaluate_condition(
    cond: ExperimentCondition,
    vectors: np.ndarray,
    items: list[dict[str, Any]],
    descriptor_version: str,
    warmup_queries: int = 20,
) -> dict[str, Any]:
    """Executa leave-one-out completo para uma condição experimental."""
    n_items = len(items)
    labels = [str(it["label"]) for it in items]
    label_counts = Counter(labels)

    engine = ImageRetrievalEngine(default_metric=cond.metric)
    engine.build_index(
        approach=cond.approach,
        vectors=vectors,
        metadata=items,
        metric=cond.metric,
        normalize_l2=cond.normalize_l2,
        index_type=cond.index_type,
        descriptor_version=descriptor_version,
        nprobe=cond.nprobe,
        ef_search=cond.ef_search,
    )
    index_size_kb = _measure_index_disk_kb(engine, cond.approach)
    entry = engine.get_entry(cond.approach)

    # Warmup para estabilizar alocadores/cache antes da medição de latência.
    for q_idx in range(min(warmup_queries, n_items)):
        engine.search(
            vectors[q_idx],
            approach=cond.approach,
            top_k=10,
            exclude_image_id=items[q_idx]["image_id"],
        )

    latencies_ms: list[float] = []
    p_scores: dict[int, list[float]] = {k: [] for k in KS}
    r_scores: dict[int, list[float]] = {k: [] for k in KS}
    ap10_scores: list[float] = []
    per_query_top5: list[dict[str, Any]] = []

    for q_idx in range(n_items):
        q_item = items[q_idx]
        q_label = labels[q_idx]
        total_rel = max(0, label_counts[q_label] - 1)

        t0 = time.perf_counter()
        results = engine.search(
            vectors[q_idx],
            approach=cond.approach,
            top_k=10,
            exclude_image_id=q_item["image_id"],
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        relevances = [str(res["label"]) == q_label for res in results]
        for k in KS:
            p_scores[k].append(precision_at_k(relevances, k))
            r_scores[k].append(recall_at_k(relevances, k, total_rel))
        ap10 = average_precision_at_k(relevances, 10, total_rel)
        ap10_scores.append(ap10)

        top5_results = results[:5]
        top5_rel = relevances[:5]
        false_positives = [
            res for res, is_rel in zip(top5_results, top5_rel) if not is_rel
        ]
        per_query_top5.append(
            {
                "query_idx": q_idx,
                "image_id": q_item["image_id"],
                "filename": q_item["filename"],
                "filepath": q_item["filepath"],
                "label": q_label,
                "p_at_5": precision_at_k(relevances, 5),
                "ap_at_10": ap10,
                "n_fp_top5": len(false_positives),
                "top5": top5_results,
                "false_positives": false_positives,
            }
        )

    # Ranking completo em lote para mAP global exato (ou profundidade ampliada em HNSW).
    prepared = _prepare_matrix(vectors, expected_dim=entry.dim, normalize=entry.normalize_l2)
    max_rel = max((c - 1 for c in label_counts.values()), default=0)
    k_full = n_items if cond.index_type != "hnsw" else min(n_items, max(100, max_rel * 3))
    _, batch_ids = entry.faiss_index.search(prepared, k_full)

    unique_labels = {lbl: idx for idx, lbl in enumerate(sorted(label_counts.keys()))}
    label_ids = np.array([unique_labels[lbl] for lbl in labels], dtype=np.int32)
    ap_global_scores: list[float] = []
    for q_idx in range(n_items):
        q_label_id = label_ids[q_idx]
        total_rel = max(0, label_counts[labels[q_idx]] - 1)
        if total_rel <= 0:
            ap_global_scores.append(0.0)
            continue
        row = batch_ids[q_idx]
        filtered = row[(row != -1) & (row != q_idx)]
        hit_positions = np.flatnonzero(label_ids[filtered] == q_label_id) + 1
        if hit_positions.size == 0:
            ap_global_scores.append(0.0)
        else:
            ap = float(
                np.sum(np.arange(1, hit_positions.size + 1, dtype=np.float64) / hit_positions)
                / total_rel
            )
            ap_global_scores.append(ap)

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    summary = {
        "condition": cond.name,
        "display_name": cond.display_name,
        "approach": cond.approach,
        "dim": int(vectors.shape[1]),
        "descriptor_version": descriptor_version,
        "metric": cond.metric,
        "normalize_l2": cond.normalize_l2,
        "index_type": cond.index_type,
        "index_params": json.dumps(entry.params, ensure_ascii=False),
        "is_ann": cond.is_ann,
        "n_queries": n_items,
        "p_at_1": float(np.mean(p_scores[1])),
        "p_at_3": float(np.mean(p_scores[3])),
        "p_at_5": float(np.mean(p_scores[5])),
        "p_at_10": float(np.mean(p_scores[10])),
        "r_at_1": float(np.mean(r_scores[1])),
        "r_at_3": float(np.mean(r_scores[3])),
        "r_at_5": float(np.mean(r_scores[5])),
        "r_at_10": float(np.mean(r_scores[10])),
        "mAP": float(np.mean(ap_global_scores)),
        "mAP_at_10": float(np.mean(ap10_scores)),
        "mean_latency_ms": float(np.mean(lat_arr)),
        "p50_latency_ms": float(np.percentile(lat_arr, 50)),
        "p95_latency_ms": float(np.percentile(lat_arr, 95)),
        "index_size_kb": index_size_kb,
    }

    # Agrega métricas por classe
    by_label: dict[str, dict[str, list[float]]] = {}
    for q_idx, q_info in enumerate(per_query_top5):
        bucket = by_label.setdefault(
            q_info["label"], {"p5": [], "r5": [], "ap": []}
        )
        bucket["p5"].append(p_scores[5][q_idx])
        bucket["r5"].append(r_scores[5][q_idx])
        bucket["ap"].append(ap_global_scores[q_idx])

    per_class = [
        {
            "condition": cond.name,
            "label": label,
            "n_queries": len(vals["ap"]),
            "mean_p_at_5": float(np.mean(vals["p5"])),
            "mean_r_at_5": float(np.mean(vals["r5"])),
            "mean_ap": float(np.mean(vals["ap"])),
        }
        for label, vals in sorted(by_label.items())
    ]

    return {
        "summary": summary,
        "per_class": per_class,
        "per_query_top5": per_query_top5,
        "ap_global": ap_global_scores,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _plot_precision_recall_curves(
    summaries: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    flat_rows = [row for row in summaries if not row["is_ann"]]
    ks = [1, 3, 5, 10]
    palette = ["#1b4965", "#ca6702", "#5fa8d3", "#2d6a4f", "#9b2226"]
    markers = ["o", "s", "^", "D", "v"]

    for metric_prefix, ylabel, title, filename in (
        ("p_at_", "Precision@k", "Curvas Precision@k — Leave-One-Out", "precision_at_k.png"),
        ("r_at_", "Recall@k", "Curvas Recall@k — Leave-One-Out", "recall_at_k.png"),
    ):
        fig, ax = plt.subplots(figsize=(8.2, 5.0))
        for idx, row in enumerate(flat_rows):
            vals = [row[f"{metric_prefix}{k}"] for k in ks]
            ax.plot(
                ks,
                vals,
                marker=markers[idx % len(markers)],
                linewidth=2.2,
                markersize=7,
                color=palette[idx % len(palette)],
                label=row["display_name"],
            )
            if idx in (0, 3):
                dy = 8 if idx == 0 else -14
                for k_val, y_val in zip(ks, vals):
                    ax.annotate(
                        f"{y_val:.3f}",
                        (k_val, y_val),
                        textcoords="offset points",
                        xytext=(0, dy),
                        ha="center",
                        fontsize=8.0,
                        color=palette[idx % len(palette)],
                    )
        ax.set_xticks(ks)
        ax.set_xlabel("k (número de imagens recuperadas)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(-0.08 if metric_prefix == "r_at_" else 0.0, 1.10)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="best", frameon=True)
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=180)
        plt.close(fig)


def _plot_map_comparison(summaries: list[dict[str, Any]], out_dir: Path) -> None:
    flat_rows = [row for row in summaries if not row["is_ann"]]
    labels = [row["display_name"] for row in flat_rows]
    maps = [row["mAP"] for row in flat_rows]
    p5s = [row["p_at_5"] for row in flat_rows]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    bars_map = ax.bar(x - width / 2, maps, width, label="mAP (ranking completo)", color="#1b4965")
    bars_p5 = ax.bar(x + width / 2, p5s, width, label="Precision@5", color="#62b6cb")

    for bars in (bars_map, bars_p5):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Pontuação (0 a 1)")
    ax.set_title("Comparação de Qualidade de Recuperação: DINOv2 vs. Tradicional e Métricas")
    ax.set_ylim(0.0, 1.12)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "map_comparison.png", dpi=180)
    plt.close(fig)


def _plot_ann_tradeoff(summaries: list[dict[str, Any]], out_dir: Path) -> None:
    deep_cos = [
        row
        for row in summaries
        if row["approach"] == "deep" and row["metric"] == "cosine"
    ]
    if len(deep_cos) < 2:
        return

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    colors = {"flat": "#1b4965", "ivf": "#ca6702", "hnsw": "#2d6a4f"}
    offsets = [(8, 8), (10, -12), (6, -16), (10, 8), (-35, 11), (-45, 11)]
    for idx, row in enumerate(deep_cos):
        c = colors.get(row["index_type"], "#333333")
        ax.scatter(
            row["mean_latency_ms"],
            row["mAP_at_10"],
            s=110,
            color=c,
            edgecolors="black",
            linewidth=0.8,
            zorder=3,
        )
        dx, dy = offsets[idx % len(offsets)]
        label = row["display_name"].replace("DINOv2 ", "")
        if row["index_type"] == "flat":
            label = "Flat (Exato)"
        ax.annotate(
            label,
            (row["mean_latency_ms"], row["mAP_at_10"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.5,
        )

    lats = [r["mean_latency_ms"] for r in deep_cos]
    maps = [r["mAP_at_10"] for r in deep_cos]
    pad_x = max(0.01, (max(lats) - min(lats)) * 0.18)
    pad_y = max(0.0006, (max(maps) - min(maps)) * 0.25)
    ax.set_xlim(min(lats) - pad_x, max(lats) + pad_x)
    ax.set_ylim(min(maps) - pad_y, max(maps) + pad_y)

    ax.set_xlabel("Latência média de busca FAISS por consulta (ms)")
    ax.set_ylabel("mAP@10")
    ax.set_title("Trade-off Qualidade vs. Latência no DINOv2 (Cosseno) por Tipo de Índice")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / "ann_tradeoff_latency_map.png", dpi=180)
    plt.close(fig)


def _resolve_img_rgb(filepath_str: str) -> np.ndarray:
    p = Path(filepath_str)
    if not p.is_absolute():
        p = ROOT / p
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        return np.full((128, 128, 3), 230, dtype=np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _export_worst_queries(
    results_by_cond: dict[str, dict[str, Any]],
    out_dir: Path,
    top_n_worst: int = 10,
) -> None:
    primary_key = (
        "deep_cosine_flat"
        if "deep_cosine_flat" in results_by_cond
        else next(iter(results_by_cond.keys()))
    )
    queries = results_by_cond[primary_key]["per_query_top5"]
    ranked_worst = sorted(
        queries,
        key=lambda q: (q["p_at_5"], q["ap_at_10"], -q["n_fp_top5"]),
    )
    selected_worst = ranked_worst[:top_n_worst]

    csv_rows: list[dict[str, Any]] = []
    md_lines = [
        f"# Log dos Piores Erros de Recuperação — Top-5 ({primary_key})",
        "",
        "Critério de relevância: mesma classe/objeto (`label`). Abaixo estão as consultas com menor `Precision@5` e `AP@10`, detalhando os falsos positivos retornados no Top-5.",
        "",
    ]

    for idx, q in enumerate(selected_worst, start=1):
        fp_desc = "; ".join(
            f"#{fp['rank']} {fp['filename']} (classe={fp['label']}, score={fp['score']:.4f}, dist={fp['distance']:.4f})"
            for fp in q["false_positives"]
        )
        if not fp_desc:
            fp_desc = "Nenhum falso positivo no Top-5"

        csv_rows.append(
            {
                "worst_rank": idx,
                "query_filename": q["filename"],
                "query_label": q["label"],
                "p_at_5": round(q["p_at_5"], 4),
                "ap_at_10": round(q["ap_at_10"], 4),
                "n_fp_top5": q["n_fp_top5"],
                "false_positives_top5": fp_desc,
            }
        )

        md_lines.append(
            f"## {idx}. Consulta: `{q['filename']}` (classe `{q['label']}`)"
        )
        md_lines.append(
            f"- **Precision@5:** `{q['p_at_5']:.2f}` | **AP@10:** `{q['ap_at_10']:.4f}` | **Falsos Positivos no Top-5:** `{q['n_fp_top5']}`"
        )
        for res in q["top5"]:
            status = "RELEVANTE" if str(res["label"]) == str(q["label"]) else "FALSO POSITIVO"
            md_lines.append(
                f"  - Rank {res['rank']}: `{res['filename']}` (`{res['label']}`) — {status} | score={res['score']:.4f}, dist={res['distance']:.4f}"
            )
        md_lines.append("")

    _write_csv(out_dir / "worst_queries_top5.csv", csv_rows)
    (out_dir / "worst_queries_top5.md").write_text("\n".join(md_lines), encoding="utf-8")

    # Prancha visual das 4 piores consultas com erros (ou 4 primeiras se não houver erros).
    panel_candidates = [q for q in ranked_worst if q["n_fp_top5"] > 0][:4]
    if not panel_candidates:
        panel_candidates = ranked_worst[:4]
    if not panel_candidates:
        return

    n_rows = len(panel_candidates)
    fig, axes = plt.subplots(n_rows, 6, figsize=(13.5, 2.95 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, q in enumerate(panel_candidates):
        ax_q = axes[r_idx, 0]
        ax_q.imshow(_resolve_img_rgb(q["filepath"]))
        ax_q.set_title(f"Consulta\n{q['filename']}\n(P@5={q['p_at_5']:.2f})", fontsize=8)
        ax_q.set_xticks([])
        ax_q.set_yticks([])
        for spine in ax_q.spines.values():
            spine.set_edgecolor("#1b4965")
            spine.set_linewidth(2.2)

        for c_idx in range(5):
            ax = axes[r_idx, c_idx + 1]
            if c_idx < len(q["top5"]):
                res = q["top5"][c_idx]
                is_rel = str(res["label"]) == str(q["label"])
                ax.imshow(_resolve_img_rgb(res["filepath"]))
                tag = "OK" if is_rel else "FP"
                ax.set_title(
                    f"#{res['rank']} [{tag}] {res['filename']}\ns={res['score']:.3f}",
                    fontsize=7.5,
                    color="#1b4332" if is_rel else "#9b2226",
                )
                for spine in ax.spines.values():
                    spine.set_edgecolor("#2d6a4f" if is_rel else "#d00000")
                    spine.set_linewidth(2.4)
            else:
                ax.axis("off")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        f"Piores Erros de Recuperação no Top-5 ({primary_key})",
        fontsize=12,
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955), h_pad=1.6)
    fig.savefig(out_dir / "worst_queries_panel.png", dpi=180)
    plt.close(fig)


def run_experiments(
    cache_dir: Path,
    out_dir: Path,
    include_ann: bool = True,
    mock_traditional: bool = False,
    mock_dim: int = 144,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Carrega embeddings em cache, executa todas as condições e exporta CSVs/gráficos."""
    manifest_path = cache_dir / "manifest.json"
    deep_path = cache_dir / "deep_embeddings.npy"
    trad_path = cache_dir / "traditional_embeddings.npy"
    if not manifest_path.exists() or not deep_path.exists():
        raise FileNotFoundError(
            f"Cache incompleto em {cache_dir}. Execute build_indices.py antes."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest["items"]
    deep_vectors = np.load(deep_path)
    deep_version = str(manifest.get("deep_version", "dinov2"))

    if mock_traditional or not trad_path.exists():
        from build_indices import generate_mock_traditional

        trad_vectors = generate_mock_traditional(len(items), dim=mock_dim, seed=seed)
        trad_version = f"mock-traditional-{mock_dim}d"
    else:
        trad_vectors = np.load(trad_path)
        trad_version = str(manifest.get("traditional_version", "traditional"))

    out_dir.mkdir(parents=True, exist_ok=True)
    conditions = default_conditions(include_ann=include_ann)

    summaries: list[dict[str, Any]] = []
    per_class_all: list[dict[str, Any]] = []
    results_by_cond: dict[str, dict[str, Any]] = {}

    for cond in conditions:
        vecs = deep_vectors if cond.approach == "deep" else trad_vectors
        version = deep_version if cond.approach == "deep" else trad_version
        if verbose:
            print(f"Avaliando {cond.name} ({cond.display_name})...", flush=True)
        res = evaluate_condition(cond, vecs, items, descriptor_version=version)
        results_by_cond[cond.name] = res
        summaries.append(res["summary"])
        if not cond.is_ann:
            per_class_all.extend(res["per_class"])
        s = res["summary"]
        if verbose:
            print(
                f"  P@1={s['p_at_1']:.4f} | P@5={s['p_at_5']:.4f} | "
                f"R@5={s['r_at_5']:.4f} | mAP={s['mAP']:.4f} | "
                f"lat={s['mean_latency_ms']:.3f} ms",
                flush=True,
            )

    _write_csv(out_dir / "metrics_summary.csv", summaries)
    _write_csv(out_dir / "per_class_metrics.csv", per_class_all)
    _plot_precision_recall_curves(summaries, out_dir)
    _plot_map_comparison(summaries, out_dir)
    if include_ann:
        _plot_ann_tradeoff(summaries, out_dir)
    _export_worst_queries(results_by_cond, out_dir)

    if verbose:
        print(f"\nRelatório experimental exportado em {out_dir}")

    return {"summaries": summaries, "out_dir": out_dir}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=ROOT / "data" / "index" / "ri" / "cache",
        help="Diretório contendo manifest.json e os arquivos .npy extraídos.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "docs" / "figuras_ri",
        help="Diretório de saída para CSVs, gráficos PNG e log de erros.",
    )
    parser.add_argument(
        "--no-ann",
        action="store_true",
        help="Avalia apenas índices exatos (Flat), pulando IVF e HNSW.",
    )
    parser.add_argument(
        "--mock-traditional",
        action="store_true",
        help="Substitui vetores tradicionais por vetores aleatórios normalizados.",
    )
    parser.add_argument("--mock-dim", type=int, default=144)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_experiments(
        cache_dir=args.cache_dir,
        out_dir=args.out_dir,
        include_ann=not args.no_ann,
        mock_traditional=args.mock_traditional,
        mock_dim=args.mock_dim,
        seed=args.seed,
        verbose=True,
    )


if __name__ == "__main__":
    main()