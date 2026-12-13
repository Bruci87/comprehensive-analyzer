"""Imagens sintéticas compartilhadas pelos testes."""
import cv2
import numpy as np
import pytest


def _dark_canvas(size=128):
    return np.full((size, size, 3), 10, dtype=np.uint8)


def synthetic_object_bgr(size=128):
    """Estrela clara sobre fundo escuro: segmentável por Otsu, com forma distinta."""
    img = _dark_canvas(size)
    c, r = size / 2.0, size * 0.32
    pts = []
    for i in range(10):
        rad = r if i % 2 == 0 else r * 0.45
        a = -np.pi / 2 + i * np.pi / 5
        pts.append([c + rad * np.cos(a), c + rad * np.sin(a)])
    cv2.fillPoly(img, [np.array(pts, dtype=np.int32)], (60, 180, 230), lineType=cv2.LINE_AA)
    return np.ascontiguousarray(img)


def synthetic_asymmetric_bgr(size=128):
    """Forma quiral (um "L"): o espelhamento não pode ser confundido com rotação."""
    img = _dark_canvas(size)
    pts = np.array([[30, 20], [55, 20], [55, 85], [105, 85], [105, 108], [30, 108]])
    pts = (pts * size / 128.0).astype(np.int32)
    cv2.fillPoly(img, [pts], (70, 200, 120), lineType=cv2.LINE_AA)
    return np.ascontiguousarray(img)


def blank_bgr(size=64):
    """Sem objeto destacável: Otsu não encontra contorno."""
    return np.full((size, size, 3), 127, dtype=np.uint8)


def rotate90(img):
    return np.ascontiguousarray(np.rot90(img))


def encode_png(arr):
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    return buf.tobytes()


def img_bytes(size=128):
    return encode_png(synthetic_object_bgr(size))


def novel_png(size=128):
    """Imagem fora da coleção, para a consulta externa do RF08."""
    img = _dark_canvas(size)
    cv2.circle(img, (size // 2, size // 2), int(size * 0.28), (200, 90, 160), -1,
               lineType=cv2.LINE_AA)
    return encode_png(img)


@pytest.fixture()
def star_bgr():
    return synthetic_object_bgr()
