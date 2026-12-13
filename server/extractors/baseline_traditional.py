"""Extrator tradicional base: segmentação -> representação -> descrição (RN03, RN04).

Implementação deliberadamente simples e substituível. Serve como linha de
comparação para a versão do Engenheiro de Processamento Digital de Imagens; a
interface não muda quando ela chegar.

O vetor é a concatenação de blocos nomeados, declarados em `blocks`, para que os
experimentos possam medir a sensibilidade de cada família de descritores e fazer
ablação sem reextrair a coleção.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from server.extractors.base import BlockSpec

N_FOURIER = 16
LBP_P, LBP_R = 8, 1
LBP_BINS = LBP_P + 2
HSV_BINS = 32
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")
GLCM_LEVELS = 32
MIN_AREA_PX = 10

# Uma máscara que cobre quase todo o quadro não é um objeto: é o Otsu não tendo
# encontrado nada. Aceitá-la daria a toda imagem não segmentável o mesmo descritor
# de retângulo, e todas pareceriam similares entre si.
MAX_AREA_FRACTION = 0.98

# O Otsu separa as duas classes, mas não diz qual delas é o objeto. Quem decide é
# a borda do quadro: o fundo é a classe que domina as bordas. Decidir pela área
# fazia todo objeto que ocupasse mais de metade do quadro virar fundo, e com ele
# some a metade de forma do descritor.
BORDER_FRACTION = 0.6

BLOCKS = [
    BlockSpec("hu", 0, 7, 1.0),
    BlockSpec("flusser", 7, 11, 1.0),
    BlockSpec("geometry", 11, 16, 1.0),
    BlockSpec("fourier", 16, 32, 1.0),
    BlockSpec("lbp", 32, 42, 1.0),
    BlockSpec("glcm", 42, 48, 1.0),
    BlockSpec("hsv", 48, 48 + 3 * HSV_BINS, 1.0),
]
DIM = BLOCKS[-1].end


def _signed_log(x: np.ndarray) -> np.ndarray:
    """Comprime 12 ordens de magnitude preservando o sinal.

    Sem isso, os momentos de ordem superior (phi7 ~ 1e-13) são aniquilados por
    qualquer normalização posterior aplicada junto de phi1 (~1e-1).
    """
    x = np.asarray(x, dtype=np.float64)
    return (-np.sign(x) * np.log10(np.abs(x) + 1e-30)).astype(np.float32)


def _flusser_invariants(mu: dict) -> np.ndarray:
    """Invariantes afins de momento I1..I4 (Flusser e Suk).

    Hu é invariante a similaridade, não a transformação afim geral: falha sob
    cisalhamento, que o projeto exige investigar. Estes quatro cobrem a lacuna.
    """
    m00 = mu["m00"]
    if m00 <= 0:
        return np.zeros(4, dtype=np.float32)

    u20, u11, u02 = mu["mu20"], mu["mu11"], mu["mu02"]
    u30, u21, u12, u03 = mu["mu30"], mu["mu21"], mu["mu12"], mu["mu03"]

    i1 = (u20 * u02 - u11**2) / m00**4
    i2 = (
        -(u30**2) * (u03**2)
        + 6 * u30 * u21 * u12 * u03
        - 4 * u30 * u12**3
        - 4 * u21**3 * u03
        + 3 * u21**2 * u12**2
    ) / m00**10
    i3 = (
        u20 * (u21 * u03 - u12**2)
        - u11 * (u30 * u03 - u21 * u12)
        + u02 * (u30 * u12 - u21**2)
    ) / m00**7
    i4 = (
        -(u20**3) * u03**2
        + 6 * u20**2 * u11 * u12 * u03
        - 3 * u20**2 * u02 * u12**2
        - 6 * u20 * u11**2 * u21 * u03
        - 6 * u20 * u11**2 * u12**2
        + 12 * u20 * u11 * u02 * u21 * u12
        - 3 * u20 * u02**2 * u21**2
        + 2 * u11**3 * u30 * u03
        + 6 * u11**3 * u21 * u12
        - 6 * u11**2 * u02 * u30 * u12
        - 6 * u11**2 * u02 * u21**2
        + 6 * u11 * u02**2 * u30 * u21
        - u02**3 * u30**2
    ) / m00**11
    return _signed_log(np.array([i1, i2, i3, i4]))


def _geometry(contour: np.ndarray, area: float) -> np.ndarray:
    perimeter = float(cv2.arcLength(contour, True))
    circularity = 4.0 * np.pi * area / (perimeter**2) if perimeter > 0 else 0.0

    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    solidity = area / hull_area if hull_area > 0 else 0.0

    _, _, bw, bh = cv2.boundingRect(contour)
    extent = area / float(bw * bh) if bw * bh > 0 else 0.0

    aspect, eccentricity = 0.0, 0.0
    if len(contour) >= 5:
        (_, _), (axis_a, axis_b), _ = cv2.fitEllipse(contour)
        major, minor = max(axis_a, axis_b), min(axis_a, axis_b)
        if major > 0:
            aspect = minor / major
            eccentricity = float(np.sqrt(max(0.0, 1.0 - (minor / major) ** 2)))

    return np.array([circularity, solidity, extent, aspect, eccentricity], dtype=np.float32)


def _fourier_descriptors(contour: np.ndarray) -> np.ndarray:
    """Módulo dos coeficientes 2..N+1 divididos por |F1|.

    O coeficiente 0 carrega a translação e é descartado; a divisão por |F1| dá
    invariância a escala; o módulo descarta a fase, dando invariância a rotação e ao
    ponto inicial do contorno.
    """
    pts = contour.reshape(-1, 2).astype(np.float64)
    if pts.shape[0] < 3:
        return np.zeros(N_FOURIER, dtype=np.float32)

    coeffs = np.fft.fft(pts[:, 0] + 1j * pts[:, 1])
    if coeffs.shape[0] < 2 or abs(coeffs[1]) < 1e-12:
        return np.zeros(N_FOURIER, dtype=np.float32)

    magnitudes = np.abs(coeffs[2 : 2 + N_FOURIER]) / abs(coeffs[1])
    out = np.zeros(N_FOURIER, dtype=np.float32)
    out[: magnitudes.shape[0]] = magnitudes
    return out


def _lbp_histogram(gray: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    codes = local_binary_pattern(gray, LBP_P, LBP_R, method="uniform")
    selected = codes[mask > 0] if mask is not None and np.any(mask) else codes.ravel()
    hist, _ = np.histogram(selected, bins=LBP_BINS, range=(0, LBP_BINS))
    total = hist.sum()
    return (hist / total).astype(np.float32) if total else np.zeros(LBP_BINS, dtype=np.float32)


def _glcm_features(gray: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    patch = gray
    if mask is not None and np.any(mask):
        ys, xs = np.nonzero(mask)
        patch = gray[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    if patch.size == 0 or min(patch.shape) < 2:
        return np.zeros(len(GLCM_PROPS), dtype=np.float32)

    quantized = (patch.astype(np.uint16) * GLCM_LEVELS // 256).astype(np.uint8)
    glcm = graycomatrix(
        quantized, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=GLCM_LEVELS, symmetric=True, normed=True,
    )
    values = []
    for prop in GLCM_PROPS:
        with np.errstate(invalid="ignore", divide="ignore"):
            v = float(np.nanmean(graycoprops(glcm, prop)))
        values.append(0.0 if not np.isfinite(v) else v)
    return np.array(values, dtype=np.float32)


def _hsv_histogram(image_bgr: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    use = mask if mask is not None and np.any(mask) else None
    ranges = ((0, 180), (0, 256), (0, 256))
    parts = []
    for channel, (lo, hi) in enumerate(ranges):
        hist = cv2.calcHist([hsv], [channel], use, [HSV_BINS], [lo, hi]).ravel()
        total = hist.sum()
        parts.append(hist / total if total else hist)
    return np.concatenate(parts).astype(np.float32)


class BaselineTraditionalExtractor:
    # Os blocos têm escalas incomparáveis entre si (momentos em log, frações
    # geométricas, histogramas), então a normalização precisa ser ajustada
    # sobre a coleção.
    needs_scaler = True
    name = "traditional"
    version = "baseline-trad-v1"
    dim = DIM
    blocks = BLOCKS

    def segment(self, image_bgr: np.ndarray) -> np.ndarray:
        """Máscara binária do objeto de interesse (RN04).

        Cinza -> desfoque -> limiar de Otsu -> abertura e fechamento morfológicos ->
        maior contorno por área. Exposta pela API como evidência de que a segmentação
        é o que alimenta a representação e a descrição.
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        if self._border_is_foreground(binary):
            binary = cv2.bitwise_not(binary)

        contour = self._largest_contour(binary)
        mask = np.zeros(gray.shape, dtype=np.uint8)
        if contour is not None:
            cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
        return mask

    @staticmethod
    def _border_is_foreground(binary: np.ndarray) -> bool:
        """True quando a classe marcada domina a moldura do quadro.

        Um objeto fotografado está rodeado pelo fundo, então o fundo é o que
        encosta na borda. Isto vale igualmente para um objeto que ocupe 20% ou
        80% do quadro, ao contrário de um critério de área.
        """
        border = np.concatenate([
            binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1],
        ])
        return bool(np.count_nonzero(border) > BORDER_FRACTION * border.size)

    @staticmethod
    def _largest_contour(binary: np.ndarray) -> np.ndarray | None:
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if area < MIN_AREA_PX or area > MAX_AREA_FRACTION * binary.size:
            return None
        return largest

    def extract(self, image_bgr: np.ndarray) -> np.ndarray:
        image_bgr = np.ascontiguousarray(image_bgr)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        mask = self.segment(image_bgr)

        contour = None
        if np.any(mask):
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            contour = max(contours, key=cv2.contourArea) if contours else None

        out = np.zeros(self.dim, dtype=np.float32)

        if contour is not None:
            mu = cv2.moments(mask, binaryImage=True)
            out[0:7] = _signed_log(cv2.HuMoments(mu).ravel())
            out[7:11] = _flusser_invariants(mu)
            out[11:16] = _geometry(contour, float(cv2.contourArea(contour)))
            out[16:32] = _fourier_descriptors(contour)

        out[32:42] = _lbp_histogram(gray, mask)
        out[42:48] = _glcm_features(gray, mask)
        out[48:] = _hsv_histogram(image_bgr, mask)

        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
