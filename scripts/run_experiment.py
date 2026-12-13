"""Harness do experimento de desempenho e escalabilidade (§7 da arquitetura).

Objetivo: caracterizar o desempenho do sistema em função do volume de imagens
indexadas, identificando o gargalo dominante e os limites de operação.

Hipótese a falsificar: em CPU, o tempo de extração domina a latência de consulta por
uma ou mais ordens de magnitude em relação ao tempo de busca no índice, para todo
N <= 7200. Em consequência, o gargalo é a extração e não o FAISS, e a latência é
aproximadamente constante em relação a N, enquanto a memória cresce linearmente.

O transporte padrão sobe um servidor real e mede pela fronteira HTTP, que é o objeto
do RN01. O transporte "asgi" roda em processo e serve apenas para verificar o próprio
harness: resultados colhidos assim não medem a fronteira e são marcados como tais na
coluna `transport`.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import os
import random
import socket
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import psutil

from scripts.index_collection import index_collection

VOLUMES = [100, 500, 1000, 2500, 5000, 7200]
APPROACHES = ["traditional", "deep"]
INDEX_TYPES = ["IndexFlatIP", "IndexIVFFlat", "IndexHNSWFlat"]
KS = [1, 10, 50, 100]
CONCURRENCIES = [1, 2, 4, 8]

REQUIRED_COLUMNS = {
    "n", "approach", "index_type", "k", "concurrency", "rep",
    "total_ms", "decode_ms", "extract_ms", "search_ms", "join_ms", "serialize_ms",
    "rss_mb", "index_disk_bytes", "ingest_ms_per_image", "query_sha256", "request_id",
    "throughput_rps", "n_results", "transport", "deep_version",
}
FIELDS = sorted(REQUIRED_COLUMNS)


def build_conditions(volumes, approaches, index_types, ks, concurrencies) -> list[dict]:
    return [
        {"n": n, "approach": a, "index_type": t, "k": k, "concurrency": c}
        for n in volumes for t in index_types for a in approaches
        for k in ks for c in concurrencies
    ]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextlib.contextmanager
def _http_server(root: Path, port: int):
    env = {**os.environ, "CBIR_ROOT": str(root)}
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "server.main:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.time() + 180
        while time.time() < deadline:
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.4)
        else:
            raise RuntimeError("o servidor não respondeu a tempo")
        yield httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=300), process.pid
    finally:
        process.terminate()
        with contextlib.suppress(Exception):
            process.wait(timeout=20)


@contextlib.contextmanager
def _asgi_server(root: Path, deep_extractor):
    from fastapi.testclient import TestClient
    from server.main import create_app

    app = create_app(root=root, deep_extractor=deep_extractor)
    with TestClient(app) as client:
        yield client, os.getpid()


def _read_phases(metrics_csv: Path) -> dict[str, dict]:
    if not metrics_csv.exists():
        return {}
    with metrics_csv.open() as handle:
        return {row["request_id"]: row for row in csv.DictReader(handle)}


def run_experiment(
    src: str | Path,
    out: str | Path,
    root: str | Path | None = None,
    deep_extractor=None,
    volumes=None,
    approaches=None,
    index_types=None,
    ks=None,
    concurrencies=None,
    reps: int = 30,
    warmup: int = 5,
    seed: int = 42,
    transport: str = "http",
    verbose: bool = False,
) -> dict:
    src, out = Path(src), Path(out)
    root = Path(root) if root else Path("data/experiment")
    volumes = volumes or VOLUMES
    approaches = approaches or APPROACHES
    index_types = index_types or INDEX_TYPES
    ks = ks or KS
    concurrencies = concurrencies or CONCURRENCIES

    query_bytes = sorted(src.rglob("*.png"))[0].read_bytes()
    query_sha256 = hashlib.sha256(query_bytes).hexdigest()

    conditions = build_conditions(volumes, approaches, index_types, ks, concurrencies)
    rng = random.Random(seed)

    # Reconstruir a coleção é caro, então as condições são agrupadas por (N, índice);
    # a ordem dos grupos e a ordem dentro de cada grupo são aleatorizadas por semente
    # registrada, para que o throttling térmico não se confunda com o efeito de N.
    groups: dict[tuple, list[dict]] = {}
    for condition in conditions:
        groups.setdefault((condition["n"], condition["index_type"]), []).append(condition)
    group_keys = list(groups)
    rng.shuffle(group_keys)
    for key in group_keys:
        rng.shuffle(groups[key])

    order, rows = [], []

    for n, index_type in group_keys:
        group_root = root / f"n{n}_{index_type}"
        started = time.perf_counter()
        built = index_collection(
            src=src, root=group_root, limit=n, seed=seed, label_from_dirname=True,
            fit_scaler=True, index_type=index_type, deep_extractor=deep_extractor,
        )
        ingest_ms_per_image = (
            (time.perf_counter() - started) * 1000.0 / max(1, built["ingested"])
        )
        metrics_csv = group_root / "data" / "metrics.csv"

        opened = (
            _asgi_server(group_root, deep_extractor) if transport == "asgi"
            else _http_server(group_root, _free_port())
        )
        with opened as (client, pid):
            process = psutil.Process(pid)
            stats = client.get("/stats").json()
            # Proveniencia viaja com os dados: resultados obtidos com pesos
            # aleatorios nao podem chegar a uma figura sem declarar que sao.
            deep_version = stats["approaches"].get("deep", {}).get("version", "")

            for _ in range(warmup):
                for approach in approaches:
                    _post_search(client, query_bytes, approach, 10)

            for condition in groups[(n, index_type)]:
                order.append(
                    f"n{condition['n']}:{condition['index_type']}:{condition['approach']}"
                    f":k{condition['k']}:c{condition['concurrency']}"
                )
                if verbose:
                    print("   ", order[-1])
                for rep in range(reps):
                    rows.append(_measure(
                        client, process, query_bytes, query_sha256, condition, rep,
                        metrics_csv, stats, ingest_ms_per_image, transport,
                        deep_version,
                    ))

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    return {
        "n_conditions": len(conditions), "n_rows": len(rows), "order": order,
        "seed": seed, "out": str(out), "transport": transport,
    }


def _post_search(client, raw: bytes, approach: str, k: int):
    return client.post(
        "/search",
        files={"image": ("q.png", raw, "image/png")},
        data={"approach": approach, "k": str(k)},
    )


def _measure(client, process, raw, query_sha256, condition, rep, metrics_csv,
             stats, ingest_ms_per_image, transport, deep_version="") -> dict:
    concurrency = condition["concurrency"]
    wall_start = time.perf_counter()
    if concurrency == 1:
        responses = [_post_search(client, raw, condition["approach"], condition["k"])]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            responses = list(pool.map(
                lambda _: _post_search(client, raw, condition["approach"], condition["k"]),
                range(concurrency),
            ))
    wall = time.perf_counter() - wall_start

    bodies = [r.json() for r in responses]
    phases = _read_phases(metrics_csv)
    request_id = responses[0].headers.get("X-Request-Id", "")
    phase = phases.get(request_id, {})

    return {
        **condition,
        "rep": rep,
        "total_ms": statistics.median(b["elapsed_ms"] for b in bodies),
        "decode_ms": float(phase.get("decode_ms", 0.0)),
        "extract_ms": float(phase.get("extract_ms", 0.0)),
        "search_ms": float(phase.get("search_ms", 0.0)),
        "join_ms": float(phase.get("join_ms", 0.0)),
        "serialize_ms": float(phase.get("serialize_ms", 0.0)),
        "throughput_rps": concurrency / wall if wall > 0 else 0.0,
        "n_results": len(bodies[0]["results"]),
        "rss_mb": process.memory_info().rss / 1e6,
        "index_disk_bytes": stats["approaches"][condition["approach"]]["disk_bytes"],
        "ingest_ms_per_image": ingest_ms_per_image,
        "query_sha256": query_sha256,
        "request_id": request_id,
        "transport": transport,
        "deep_version": deep_version,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--out", default=Path("data/results.csv"), type=Path)
    parser.add_argument("--root", default=Path("data/experiment"), type=Path)
    parser.add_argument("--volumes", type=int, nargs="+", default=VOLUMES)
    parser.add_argument("--approaches", nargs="+", default=APPROACHES)
    parser.add_argument("--index-types", nargs="+", default=INDEX_TYPES)
    parser.add_argument("--ks", type=int, nargs="+", default=KS)
    parser.add_argument("--concurrencies", type=int, nargs="+", default=CONCURRENCIES)
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--transport", choices=["http", "asgi"], default="http")
    args = parser.parse_args()

    summary = run_experiment(
        src=args.src, out=args.out, root=args.root, volumes=args.volumes,
        approaches=args.approaches, index_types=args.index_types, ks=args.ks,
        concurrencies=args.concurrencies, reps=args.reps, warmup=args.warmup,
        seed=args.seed, transport=args.transport, verbose=True,
    )
    print(f"{summary['n_rows']} medições em {summary['n_conditions']} condições "
          f"-> {summary['out']} (semente {summary['seed']}, transporte {summary['transport']})")


if __name__ == "__main__":
    main()
