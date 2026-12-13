"""Testes do empacotamento da entrega e da documentação mínima (RN08, restrição R8)."""
import zipfile
from pathlib import Path

import pytest

from scripts.make_release import EXCLUDED_PREFIXES, make_release

ROOT = Path(__file__).resolve().parent.parent
SIGAA_LIMIT = 15 * 1024 * 1024

REQUIRED_IN_ZIP = [
    "README.md",
    "requirements.txt",
    "docs/arquitetura.md",
    "docs/base-de-imagens.md",
    "server/main.py",
    "server/extractors/base.py",
    "client/index.html",
    "scripts/index_collection.py",
    "scripts/run_experiment.py",
]


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    path = make_release(tmp_path_factory.mktemp("rel") / "entrega.zip", root=ROOT)
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
    return path, names


def test_release_is_within_the_sigaa_size_limit(release):
    path, _ = release
    assert path.stat().st_size <= SIGAA_LIMIT, f"{path.stat().st_size / 1e6:.1f} MB"


def test_release_excludes_the_image_collection(release):
    _, names = release
    assert not any(n.startswith("data/collection/") for n in names)
    assert not any(n.startswith("data/raw/") for n in names)


def test_release_excludes_the_indices(release):
    # Índices são reconstruídos pela ingestão; empacotá-los só gastaria o limite.
    _, names = release
    assert not any(n.endswith(".faiss") for n in names)


def test_release_excludes_development_artefacts(release):
    _, names = release
    for prefix in EXCLUDED_PREFIXES:
        assert not any(n.startswith(prefix) for n in names), prefix


def test_release_contains_every_required_artefact(release):
    _, names = release
    for required in REQUIRED_IN_ZIP:
        assert required in names, required


def test_release_contains_the_tests(release):
    # A banca precisa conseguir rodar a suíte para verificar as evidências.
    _, names = release
    assert any(n.startswith("tests/") for n in names)


def test_readme_documents_installation_and_execution():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for section in ("## Instalação", "## Execução", "## Uso", "## Base de imagens",
                    "## Testes", "## Experimento"):
        assert section in text, section


def test_readme_links_the_image_collection():
    # R8: a base não cabe no .zip, então o link tem de constar na documentação.
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "coil-100" in text.lower()


def test_uml_diagrams_exist_and_are_mermaid():
    for name in ("componentes.md", "sequencia-consulta.md"):
        text = (ROOT / "docs" / "diagramas" / name).read_text(encoding="utf-8")
        assert "```mermaid" in text, name


def test_requirements_pin_every_version():
    lines = [
        line.strip()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert lines
    assert all("==" in line for line in lines), [l for l in lines if "==" not in l]
