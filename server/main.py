"""Fronteira HTTP do sistema (RN01) e instrumentação do experimento.

O cliente é um processo separado que fala com este servidor por HTTP. Essa fronteira
não é decorativa: é a evidência do RN01 e o objeto de medição do experimento de
desempenho, e é por isso que a interface não foi escrita como aplicação no mesmo
processo do servidor.
"""
from __future__ import annotations

import csv
import os
import time
import uuid
from contextlib import asynccontextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Annotated, Literal

import cv2
import faiss
import numpy as np
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from server import config
from server.context import Context
from server.ingest import decode_image

Approach = Literal["traditional", "deep"]
Metric = Literal["cosine", "l2"]

METRIC_FIELDS = (
    "request_id", "route", "approach", "k", "n_results",
    "total_ms", "decode_ms", "extract_ms", "search_ms", "join_ms", "serialize_ms",
)

_timings: ContextVar[dict | None] = ContextVar("timings", default=None)


class phase:
    """Cronometra uma fase da requisição e a soma ao registro da requisição atual."""

    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        record = _timings.get()
        if record is not None:
            key = f"{self.name}_ms"
            record[key] = record.get(key, 0.0) + (time.perf_counter() - self.start) * 1000.0
        return False


def note(**fields) -> None:
    record = _timings.get()
    if record is not None:
        record.update(fields)


def read_upload(image: UploadFile) -> bytes:
    """Le o corpo enviado e aplica o limite de tamanho.

    Sincrona de proposito: os endpoints que fazem trabalho de CPU (decodificacao,
    extracao, busca, SQLite) sao declarados `def` para que o FastAPI os execute no
    threadpool. Declarados `async`, bloqueariam o event loop e a concorrencia nao
    produziria paralelismo nenhum, porque OpenCV, torch e FAISS so liberam o GIL
    fora dele.
    """
    raw = image.file.read()
    if len(raw) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"arquivo de {len(raw)} bytes excede o limite de "
                   f"{config.MAX_UPLOAD_BYTES} bytes",
        )
    return raw


def decode_or_400(raw: bytes) -> np.ndarray:
    try:
        with phase("decode"):
            return decode_image(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def create_app(root: str | Path | None = None, deep_extractor=None,
               index_type: str | None = None) -> FastAPI:
    root = Path(root) if root is not None else config.ROOT

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ctx = Context(root, deep_extractor=deep_extractor, index_type=index_type)
        # Descarta a inicialização tardia do PyTorch, que de outro modo apareceria
        # como um outlier na primeira medição de latência do experimento.
        if hasattr(ctx.extractors["deep"], "warmup"):
            ctx.extractors["deep"].warmup()
        app.state.ctx = ctx
        yield
        ctx.ingest.save_indices()

    app = FastAPI(
        title="Recuperação de Informação por Imagem",
        description="Sistema CBIR com abordagem tradicional (PDI) e profunda (DINOv2).",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def record_metrics(request: Request, call_next):
        record = {"request_id": uuid.uuid4().hex[:12], "route": request.url.path}
        token = _timings.set(record)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            record["total_ms"] = (time.perf_counter() - started) * 1000.0
            _timings.reset(token)
            _append_metrics(request.app.state.ctx.metrics_csv, record)
        response.headers["X-Request-Id"] = record["request_id"]
        return response

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/stats")
    def stats(request: Request):
        ctx: Context = request.app.state.ctx
        approaches = {}
        for name, extractor in ctx.extractors.items():
            index = ctx.indices[name]
            state = ctx.repo.get_index_state(name)
            approaches[name] = {
                "dim": extractor.dim,
                "version": extractor.version,
                "index_type": index.index_type,
                "n_vectors": index.size(),
                "disk_bytes": index.disk_bytes(),
                "descriptor_version": state["descriptor_version"] if state else None,
                "stale": name in ctx.stale,
                "blocks": [
                    {"name": b.name, "start": b.start, "end": b.end, "weight": b.weight}
                    for b in extractor.blocks
                ],
                "model_id": getattr(extractor, "model_id", None),
            }
        return {
            "n_images": ctx.repo.count(),
            "faiss_version": faiss.__version__,
            "approaches": approaches,
        }

    @app.post("/images", status_code=201)
    def add_image(
        request: Request,
        image: UploadFile,
        label: Annotated[str | None, Form()] = None,
    ):
        ctx: Context = request.app.state.ctx
        raw = read_upload(image)
        decoded = decode_or_400(raw)
        return ctx.ingest.ingest_bytes(
            raw, image.filename or "sem-nome", label, decoded=decoded
        )

    @app.post("/search")
    def search(
        request: Request,
        image: UploadFile,
        approach: Annotated[Approach, Form()] = "deep",
        k: Annotated[int, Form(gt=0, le=1000)] = 10,
        metric: Annotated[Metric, Form()] = "cosine",
    ):
        ctx: Context = request.app.state.ctx
        ctx.require_fresh(approach)

        started = time.perf_counter()
        raw = read_upload(image)
        decoded = decode_or_400(raw)

        with phase("extract"):
            query = ctx.ingest.featurize(decoded, approach)
        with phase("search"):
            ids, scores, distances = ctx.indices[approach].search_metric(
                query.reshape(1, -1), k, metric=metric
            )
        with phase("join"):
            rows = ctx.repo.get_by_ids(ids)

        with phase("serialize"):
            by_id = {int(r["id"]): r for r in rows}
            results = [
                {
                    "rank": rank,
                    "id": int(image_id),
                    "filename": by_id[image_id]["filename"],
                    "label": by_id[image_id]["label"],
                    "score": float(score),
                    "distance": float(distance),
                    "thumb_url": f"/images/{image_id}/thumb",
                }
                for rank, (image_id, score, distance) in enumerate(
                    zip(ids, scores, distances), start=1
                )
                if image_id in by_id
            ]

        note(approach=approach, k=k, n_results=len(results))
        return {
            "approach": approach,
            "metric": metric,
            "k": k,
            "elapsed_ms": (time.perf_counter() - started) * 1000.0,
            "results": results,
        }

    @app.get("/images/{image_id}")
    def get_image(request: Request, image_id: int):
        ctx: Context = request.app.state.ctx
        path = ctx.ingest.image_path(ctx.row_or_404(image_id))
        if not path.exists():
            raise HTTPException(status_code=404, detail="arquivo ausente do disco")
        return Response(content=path.read_bytes(), media_type="image/png")

    @app.get("/images/{image_id}/thumb")
    def get_thumb(request: Request, image_id: int):
        ctx: Context = request.app.state.ctx
        path = ctx.ingest.thumb_path(ctx.row_or_404(image_id))
        if not path.exists():
            raise HTTPException(status_code=404, detail="miniatura ausente do disco")
        return Response(content=path.read_bytes(), media_type="image/jpeg")

    @app.get("/images/{image_id}/segmentation")
    def get_segmentation(request: Request, image_id: int):
        """A máscara que alimentou os algoritmos de representação e descrição (RN04)."""
        ctx: Context = request.app.state.ctx
        extractor = ctx.extractors["traditional"]
        if not hasattr(extractor, "segment"):
            raise HTTPException(
                status_code=404,
                detail="o extrator tradicional carregado não expõe a segmentação",
            )
        image = ctx.ingest.read_image(ctx.row_or_404(image_id))
        ok, buffer = cv2.imencode(".png", extractor.segment(image))
        if not ok:
            raise HTTPException(status_code=500, detail="falha ao codificar a máscara")
        return Response(content=buffer.tobytes(), media_type="image/png")

    @app.get("/images/{image_id}/descriptor")
    def get_descriptor(request: Request, image_id: int, approach: Approach = "traditional"):
        """Descritores numéricos por bloco, antes da normalização (RF09)."""
        ctx: Context = request.app.state.ctx
        extractor = ctx.extractors[approach]
        image = ctx.ingest.read_image(ctx.row_or_404(image_id))
        vector = ctx.ingest.raw_features(image, approach)
        return {
            "approach": approach,
            "version": extractor.version,
            "dim": extractor.dim,
            "blocks": {
                b.name: [float(x) for x in vector[b.start:b.end]]
                for b in extractor.blocks
            },
        }

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    client_dir = root / "client"
    if (client_dir / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(client_dir), html=True), name="client")

    app.state.client_dir = client_dir
    return app


def _append_metrics(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        writer.writerow({field: record.get(field, 0.0) for field in METRIC_FIELDS})


app = create_app()