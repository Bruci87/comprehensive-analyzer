"""Gera uma coleção de imagens sintética e determinística.

Substituto da COIL-100 em ambientes sem acesso ao repositório da base (ver
`docs/base-de-imagens.md`). Reproduz o que importa para o sistema: um diretório
por objeto, várias poses por objeto, objeto claro sobre fundo escuro e uniforme,
e rótulo de relevância derivável do nome do diretório.

Diferença em relação à COIL-100, que deve constar nos relatórios: as poses aqui
são rotações no plano, não rotações de mesa giratória, portanto não há variação
de perspectiva nem de auto-oclusão.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

SHAPES = ("circle", "square", "triangle", "star", "cross", "hexagon", "diamond", "ellipse")
TEXTURES = ("plain", "stripes", "dots")


def _polygon(shape: str, size: int) -> np.ndarray | None:
    """Vértices do polígono centrado, ou None para formas desenhadas por primitiva."""
    c = size / 2.0
    r = size * 0.30
    if shape == "square":
        return np.array([[c - r, c - r], [c + r, c - r], [c + r, c + r], [c - r, c + r]])
    if shape == "triangle":
        return np.array([[c, c - r], [c + r, c + r * 0.8], [c - r, c + r * 0.8]])
    if shape == "diamond":
        return np.array([[c, c - r], [c + r * 0.7, c], [c, c + r], [c - r * 0.7, c]])
    if shape == "cross":
        t = r * 0.38
        return np.array([
            [c - t, c - r], [c + t, c - r], [c + t, c - t], [c + r, c - t],
            [c + r, c + t], [c + t, c + t], [c + t, c + r], [c - t, c + r],
            [c - t, c + t], [c - r, c + t], [c - r, c - t], [c - t, c - t],
        ])
    if shape == "hexagon":
        a = np.linspace(0, 2 * np.pi, 7)[:-1]
        return np.stack([c + r * np.cos(a), c + r * np.sin(a)], axis=1)
    if shape == "star":
        pts = []
        for i in range(10):
            rad = r if i % 2 == 0 else r * 0.45
            a = -np.pi / 2 + i * np.pi / 5
            pts.append([c + rad * np.cos(a), c + rad * np.sin(a)])
        return np.array(pts)
    return None


def _render_object(index: int, size: int, seed: int) -> np.ndarray:
    """Imagem BGR do objeto `index` na pose zero. Determinística em (index, size, seed)."""
    rng = np.random.default_rng(seed * 10_000 + index)
    shape = SHAPES[index % len(SHAPES)]
    texture = TEXTURES[(index // len(SHAPES)) % len(TEXTURES)]

    canvas = rng.integers(6, 20, size=(size, size, 3), dtype=np.uint8)

    mask = np.zeros((size, size), dtype=np.uint8)
    c, r = int(size / 2), int(size * 0.30)
    poly = _polygon(shape, size)
    if poly is not None:
        cv2.fillPoly(mask, [poly.astype(np.int32)], 255, lineType=cv2.LINE_AA)
    elif shape == "circle":
        cv2.circle(mask, (c, c), r, 255, -1, lineType=cv2.LINE_AA)
    else:  # ellipse
        cv2.ellipse(mask, (c, c), (r, int(r * 0.55)), 0, 0, 360, 255, -1, lineType=cv2.LINE_AA)

    hue = int((index * 180 / 100) % 180)
    base = np.zeros((size, size, 3), dtype=np.uint8)
    base[:] = cv2.cvtColor(np.uint8([[[hue, 200, 230]]]), cv2.COLOR_HSV2BGR)[0, 0]

    if texture == "stripes":
        period = max(4, size // 12)
        stripe = ((np.arange(size) // period) % 2).astype(np.uint8)
        modulation = np.where(stripe[:, None], 1.0, 0.55)
        base = (base * modulation[:, :, None]).astype(np.uint8)
    elif texture == "dots":
        period = max(6, size // 10)
        yy, xx = np.mgrid[0:size, 0:size]
        dots = ((yy % period < period // 2) & (xx % period < period // 2))
        base = (base * np.where(dots, 0.55, 1.0)[:, :, None]).astype(np.uint8)

    out = np.where(mask[:, :, None] > 0, base, canvas)
    return np.ascontiguousarray(out, dtype=np.uint8)


def make_synthetic_collection(
    outdir: str | Path,
    n_objects: int = 20,
    n_angles: int = 24,
    size: int = 128,
    seed: int = 42,
) -> dict:
    """Escreve `n_objects` diretórios com `n_angles` poses cada. Devolve o resumo."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written = 0
    for i in range(n_objects):
        objdir = outdir / f"obj{i + 1:02d}"
        objdir.mkdir(exist_ok=True)
        pose_zero = _render_object(i, size, seed)
        for a in range(n_angles):
            angle = a * 360.0 / n_angles
            mat = cv2.getRotationMatrix2D((size / 2.0, size / 2.0), angle, 1.0)
            img = cv2.warpAffine(
                pose_zero, mat, (size, size),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
            )
            cv2.imwrite(str(objdir / f"{int(angle):03d}.png"), img)
            written += 1
    return {"n_objects": n_objects, "n_angles": n_angles, "n_images": written,
            "size": size, "seed": seed, "outdir": str(outdir)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/raw", type=Path)
    p.add_argument("--objects", default=20, type=int)
    p.add_argument("--angles", default=24, type=int)
    p.add_argument("--size", default=128, type=int)
    p.add_argument("--seed", default=42, type=int)
    a = p.parse_args()
    out = make_synthetic_collection(a.out, a.objects, a.angles, a.size, a.seed)
    print(f"{out['n_images']} imagens em {out['outdir']} "
          f"({out['n_objects']} objetos x {out['n_angles']} poses, {out['size']}px)")


if __name__ == "__main__":
    main()
