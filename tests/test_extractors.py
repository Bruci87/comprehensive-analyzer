"""Testes dos extratores base (RN03, RN04, RN05).

O extrator profundo recebe o backbone por injeção, para que a tubulação
(BGR->RGB, pré-processamento, token CLS, dimensionalidade, determinismo) seja
verificável sem baixar pesos pré-treinados.
"""
import numpy as np
import pytest
from transformers import Dinov2Config, Dinov2Model

from server.extractors.baseline_deep import BaselineDeepExtractor
from server.extractors.baseline_traditional import BaselineTraditionalExtractor
from tests.conftest import (
    blank_bgr,
    rotate90,
    synthetic_asymmetric_bgr,
    synthetic_object_bgr,
)

TRAD_DIM = 144


@pytest.fixture(scope="module")
def tiny_dinov2():
    """Arquitetura real do DINOv2, pesos aleatórios, construída localmente."""
    config = Dinov2Config(
        hidden_size=768, num_hidden_layers=2, num_attention_heads=12,
        intermediate_size=1536, image_size=224, patch_size=14,
    )
    model = Dinov2Model(config)
    model.eval()
    return model


@pytest.fixture(scope="module")
def deep(tiny_dinov2):
    return BaselineDeepExtractor(model=tiny_dinov2)


@pytest.fixture()
def trad():
    return BaselineTraditionalExtractor()


def _block(extractor, name):
    return next(b for b in extractor.blocks if b.name == name)


# --- abordagem tradicional ---------------------------------------------------

def test_traditional_output_shape_and_dtype(trad):
    v = trad.extract(synthetic_object_bgr())
    assert v.shape == (TRAD_DIM,)
    assert v.dtype == np.float32


def test_traditional_declared_dim_matches_output(trad):
    assert trad.extract(synthetic_object_bgr()).shape[0] == trad.dim


def test_traditional_blocks_cover_dim_without_overlap(trad):
    covered = sorted((b.start, b.end) for b in trad.blocks)
    assert covered[0][0] == 0
    assert covered[-1][1] == trad.dim
    assert all(a[1] == b[0] for a, b in zip(covered, covered[1:]))


def test_traditional_is_deterministic(trad):
    img = synthetic_object_bgr()
    assert np.array_equal(trad.extract(img), trad.extract(img))


def test_traditional_never_returns_nan(trad):
    assert not np.isnan(trad.extract(synthetic_object_bgr())).any()


def test_traditional_on_blank_image_returns_valid_vector(trad):
    # Segmentação vazia: não pode lançar exceção nem produzir NaN.
    v = trad.extract(blank_bgr())
    assert v.shape == (TRAD_DIM,)
    assert not np.isnan(v).any()


def test_traditional_zeroes_shape_blocks_when_segmentation_is_empty(trad):
    # Os blocos de forma precisam ser reconhecivelmente ausentes, não lixo.
    v = trad.extract(blank_bgr())
    for name in ("hu", "flusser", "geometry", "fourier"):
        b = _block(trad, name)
        assert np.allclose(v[b.start:b.end], 0.0), f"bloco {name} não foi zerado"


def test_traditional_treats_full_frame_mask_as_segmentation_failure(trad):
    # Imagem uniforme faz o Otsu marcar o quadro inteiro. Aceitar isso daria a toda
    # imagem não segmentável o mesmo descritor de retângulo, e elas pareceriam
    # similares entre si — falha de qualidade sem sintoma.
    assert not np.any(trad.segment(blank_bgr()))


def test_traditional_segments_dark_object_on_light_background(trad):
    # A polaridade do Otsu depende do fundo. Sem correção, o "objeto" segmentado
    # seria o fundo, e o descritor descreveria o quadro, não o objeto.
    import cv2

    img = np.full((128, 128, 3), 230, dtype=np.uint8)
    cv2.circle(img, (64, 64), 30, (30, 30, 30), -1, lineType=cv2.LINE_AA)
    mask = trad.segment(img)
    fraction = np.count_nonzero(mask) / mask.size
    assert 0.10 < fraction < 0.35, f"fração segmentada {fraction:.3f}"


def test_traditional_distinguishes_different_shapes(trad):
    # Se formas distintas produzissem o mesmo descritor, a abordagem tradicional
    # não teria poder discriminativo algum.
    a = trad.extract(synthetic_object_bgr())
    b = trad.extract(synthetic_asymmetric_bgr())
    assert not np.allclose(a, b, atol=1e-3)


def test_hu_block_is_approximately_rotation_invariant(trad):
    img = synthetic_object_bgr()
    hu = _block(trad, "hu")
    a = trad.extract(img)[hu.start:hu.end]
    b = trad.extract(rotate90(img))[hu.start:hu.end]
    assert np.allclose(a, b, rtol=0.15, atol=0.05)


def test_hu_phi7_changes_sign_under_mirroring(trad):
    # A decisão de preservar o sinal de phi7 tem efeito observável: é a única
    # pista de reflexão no bloco de forma.
    img = synthetic_asymmetric_bgr()
    hu = _block(trad, "hu")
    a = trad.extract(img)[hu.start + 6]
    b = trad.extract(np.ascontiguousarray(np.fliplr(img)))[hu.start + 6]
    assert np.sign(a) != np.sign(b)


def test_flusser_block_is_more_shear_invariant_than_hu(trad):
    # É a razão de existir do bloco: Hu é invariante a similaridade, não a
    # transformação afim, e cisalhamento está entre as transformações que o projeto
    # exige investigar. Se os invariantes afins não ganharem de Hu aqui, a fórmula
    # está errada e o bloco não serve para nada.
    import cv2

    img = synthetic_asymmetric_bgr(256)
    shear = np.array([[1.0, 0.25, -0.25 * 128], [0.0, 1.0, 0.0]], dtype=np.float32)
    sheared = cv2.warpAffine(img, shear, (256, 256), borderValue=(10, 10, 10))

    a, b = trad.extract(img), trad.extract(sheared)
    hu, fl = _block(trad, "hu"), _block(trad, "flusser")

    def drift(block):
        x, y = a[block.start:block.end], b[block.start:block.end]
        return float(np.mean(np.abs(x - y) / (np.abs(x) + 1e-6)))

    assert drift(fl) < drift(hu), f"flusser {drift(fl):.4f} não melhor que hu {drift(hu):.4f}"


def test_traditional_exposes_segmentation_mask(trad):
    # Evidência direta do RN04: a máscara que alimentou os descritores.
    mask = trad.segment(synthetic_object_bgr())
    assert mask.dtype == np.uint8
    assert mask.shape == (128, 128)
    assert 0 < np.count_nonzero(mask) < mask.size


def test_traditional_accepts_non_square_images(trad):
    img = synthetic_object_bgr()[20:100, :]
    assert trad.extract(np.ascontiguousarray(img)).shape == (TRAD_DIM,)


# --- abordagem profunda ------------------------------------------------------

def test_deep_output_shape_and_dtype(deep):
    v = deep.extract(synthetic_object_bgr())
    assert v.shape == (768,)
    assert v.dtype == np.float32


def test_deep_declared_dim_matches_output(deep):
    assert deep.extract(synthetic_object_bgr()).shape[0] == deep.dim


def test_deep_is_deterministic(deep):
    img = synthetic_object_bgr()
    assert np.allclose(deep.extract(img), deep.extract(img), atol=1e-6)


def test_deep_never_returns_nan(deep):
    assert not np.isnan(deep.extract(synthetic_object_bgr())).any()


def test_deep_distinguishes_different_images(deep):
    a = deep.extract(synthetic_object_bgr())
    b = deep.extract(synthetic_asymmetric_bgr())
    assert not np.allclose(a, b, atol=1e-4)


def test_deep_reports_the_model_identifier(deep):
    # Evidência do RN05, exposta por /stats.
    assert deep.model_id == "facebook/dinov2-base"


def test_deep_declares_a_single_block_covering_its_dimensionality(deep):
    assert len(deep.blocks) == 1
    assert (deep.blocks[0].start, deep.blocks[0].end) == (0, deep.dim)


def test_deep_preprocessing_converts_bgr_to_rgb(deep):
    # Alimentar o modelo com BGR degradaria a recuperação sem erro visível.
    bgr = np.zeros((32, 32, 3), dtype=np.uint8)
    bgr[:, :, 2] = 255  # vermelho puro em BGR
    tensor = deep.preprocess(bgr)
    red, green, blue = (tensor[0, c].mean().item() for c in range(3))
    assert red > green and red > blue


def test_deep_preprocessing_produces_the_expected_tensor_shape(deep):
    assert tuple(deep.preprocess(synthetic_object_bgr()).shape) == (1, 3, 224, 224)


@pytest.mark.requires_network
def test_deep_with_pretrained_weights_matches_official_processor():
    """Roda onde huggingface.co está acessível: confirma o pré-processamento próprio
    contra o AutoImageProcessor oficial e carrega os pesos reais."""
    from transformers import AutoImageProcessor

    extractor = BaselineDeepExtractor()
    img = synthetic_object_bgr()
    ours = extractor.extract(img)
    assert ours.shape == (768,)

    processor = AutoImageProcessor.from_pretrained(extractor.model_id)
    rgb = img[:, :, ::-1]
    official = processor(images=rgb, return_tensors="pt")["pixel_values"]
    assert np.allclose(
        extractor.preprocess(img).numpy(), official.numpy(), atol=2e-2
    )


# --- modo offline (ambiente sem acesso aos pesos) ----------------------------

def test_random_init_marks_itself_as_not_pretrained():
    """Permite subir o sistema sem os pesos, mas de forma que nenhum resultado
    produzido assim possa ser confundido com resultado real: a versão do descritor
    carrega o aviso, e é ela que vai para o index_state."""
    extractor = BaselineDeepExtractor.random_init()
    assert "NOT-PRETRAINED" in extractor.version
    assert extractor.dim == 768


def test_random_init_produces_usable_vectors():
    extractor = BaselineDeepExtractor.random_init()
    v = extractor.extract(synthetic_object_bgr())
    assert v.shape == (768,)
    assert not np.isnan(v).any()


def test_random_init_version_differs_from_pretrained_version():
    # É o que faz o índice construído offline ficar obsoleto ao trocar pelos pesos
    # reais, em vez de ser reaproveitado silenciosamente.
    assert BaselineDeepExtractor.random_init().version != BaselineDeepExtractor.version
