"""Testes de contrato entre o cliente e a API.

O cliente é HTML e JavaScript, fora do alcance do pytest. O que se pode testar aqui
é a classe de erro mais provável e mais silenciosa: o cliente chamar uma rota que o
servidor não registra, ou reordenar resultados que já vieram ordenados.
"""
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from transformers import Dinov2Config, Dinov2Model

from server.extractors.baseline_deep import BaselineDeepExtractor
from server.main import create_app

CLIENT_DIR = Path(__file__).resolve().parent.parent / "client"


def _read(name: str) -> str:
    return (CLIENT_DIR / name).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("root")
    for name in ("index.html", "app.js", "style.css"):
        (root / "client").mkdir(exist_ok=True)
        (root / "client" / name).write_text(_read(name), encoding="utf-8")
    model = Dinov2Model(
        Dinov2Config(hidden_size=768, num_hidden_layers=2, num_attention_heads=12,
                     intermediate_size=1536, image_size=224, patch_size=14)
    )
    app = create_app(root=root, deep_extractor=BaselineDeepExtractor(model=model))
    with TestClient(app) as c:
        yield c


def test_client_files_exist():
    for name in ("index.html", "app.js", "style.css"):
        assert (CLIENT_DIR / name).exists(), name


def test_root_serves_the_client(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "<title>" in response.text


def test_static_assets_are_served(client):
    for name, kind in (("app.js", "javascript"), ("style.css", "css")):
        response = client.get(f"/{name}")
        assert response.status_code == 200, name
        assert kind in response.headers["content-type"]


def test_every_endpoint_referenced_by_app_js_exists_in_the_api(client):
    referenced = set(re.findall(r"""fetch\(\s*[`'"](/[^`'"?]*)""", _read("app.js")))
    assert referenced, "nenhuma chamada fetch encontrada em app.js"

    registered = {r.path for r in client.app.routes if hasattr(r, "path")}
    for path in referenced:
        literal = path in registered
        templated = any(
            re.fullmatch(re.sub(r"\{[^}]+\}", r"[^/]+", r), path) for r in registered
        )
        assert literal or templated, f"cliente chama {path}, que a API não registra"


def test_app_js_sends_approach_and_k():
    source = _read("app.js")
    assert "approach" in source
    assert re.search(r"""append\(\s*['"]k['"]""", source), "app.js não envia k"


def test_app_js_does_not_sort_results_client_side():
    # A ordem é o resultado do ranking de similaridade (RF05). Reordenar no cliente
    # esconderia um erro de ranking do servidor.
    assert ".sort(" not in _read("app.js")


def test_app_js_has_no_external_dependencies():
    # O sistema tem de rodar sem rede, conforme a documentação de instalação.
    html = _read("index.html")
    assert "http://" not in html and "https://" not in html


def test_index_html_offers_both_approaches():
    html = _read("index.html")
    assert 'value="traditional"' in html
    assert 'value="deep"' in html
