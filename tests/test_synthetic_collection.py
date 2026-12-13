"""Testes do gerador de coleção sintética (substituto da COIL-100 neste ambiente)."""
import hashlib

import cv2
import numpy as np

from scripts.make_synthetic_collection import make_synthetic_collection


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_creates_one_directory_per_object(tmp_path):
    out = make_synthetic_collection(tmp_path, n_objects=5, n_angles=4, size=64, seed=1)
    assert out["n_objects"] == 5
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_dir()) == [
        "obj01", "obj02", "obj03", "obj04", "obj05"
    ]


def test_creates_one_image_per_angle(tmp_path):
    make_synthetic_collection(tmp_path, n_objects=3, n_angles=8, size=64, seed=1)
    for d in tmp_path.iterdir():
        assert len(list(d.glob("*.png"))) == 8


def test_images_have_requested_size_and_three_channels(tmp_path):
    make_synthetic_collection(tmp_path, n_objects=2, n_angles=2, size=96, seed=1)
    img = cv2.imread(str(next(tmp_path.glob("obj01/*.png"))))
    assert img.shape == (96, 96, 3)


def test_same_seed_produces_byte_identical_collection(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    make_synthetic_collection(a, n_objects=3, n_angles=4, size=64, seed=7)
    make_synthetic_collection(b, n_objects=3, n_angles=4, size=64, seed=7)
    for pa in sorted(a.rglob("*.png")):
        assert _sha(pa) == _sha(b / pa.relative_to(a))


def test_different_objects_are_distinguishable(tmp_path):
    # Se dois objetos fossem idênticos, o ground truth de relevância seria ambíguo
    # e o experimento de recuperação mediria ruído.
    make_synthetic_collection(tmp_path, n_objects=10, n_angles=1, size=64, seed=3)
    firsts = [_sha(next(d.glob("*.png"))) for d in sorted(tmp_path.iterdir())]
    assert len(set(firsts)) == 10


def test_object_is_segmentable_from_background(tmp_path):
    # A coleção precisa ser segmentável por Otsu, senão a abordagem tradicional
    # não tem o que descrever e a Tarefa 4 mede o extrator contra um caso impossível.
    make_synthetic_collection(tmp_path, n_objects=4, n_angles=1, size=128, seed=5)
    for d in sorted(tmp_path.iterdir()):
        gray = cv2.imread(str(next(d.glob("*.png"))), cv2.IMREAD_GRAYSCALE)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        fraction = float(np.count_nonzero(mask)) / mask.size
        assert 0.02 < fraction < 0.80, f"{d.name}: fração segmentada {fraction:.3f}"
