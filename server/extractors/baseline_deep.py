"""Extrator profundo: embedding do DINOv2 pré-treinado (RN05).

Sem treino nem ajuste fino, conforme o enunciado dispensa explicitamente.

O backbone entra por injeção no construtor. Isso existe por duas razões: torna a
tubulação (conversão de espaço de cor, pré-processamento, extração do token CLS)
verificável sem baixar pesos, e permite trocar `dinov2-base` por `dinov2-small` sem
alterar o resto do sistema, caso a indexação completa em CPU não caiba no prazo.
"""
from __future__ import annotations

import numpy as np
import torch

from server.extractors.base import BlockSpec

MODEL_ID = "facebook/dinov2-base"
IMAGE_SIZE = 224
# O processador oficial redimensiona o menor lado para 256 com interpolação
# bicúbica e recorta o centro em 224. Redimensionar direto para 224x224
# achataria a proporção de qualquer imagem não quadrada, levando ao modelo uma
# geometria fora da distribuição em que os pesos foram treinados.
SHORTEST_EDGE = 256
DIM = 768

# Estatísticas do ImageNet, que é como o DINOv2 foi pré-treinado.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class BaselineDeepExtractor:
    # O embedding já é um espaço homogêneo e comparável por cosseno. Aplicar
    # z-score por dimensão o branquearia com estatísticas da coleção, tornando o
    # índice dependente dela e contradizendo o que a documentação afirma que a
    # pipeline profunda faz.
    needs_scaler = False
    name = "deep"
    version = "dinov2-base-v1"
    dim = DIM
    blocks = [BlockSpec("dinov2_cls", 0, DIM, 1.0)]

    def __init__(self, model=None, model_id: str = MODEL_ID, num_threads: int | None = None):
        self.model_id = model_id
        if num_threads:
            torch.set_num_threads(num_threads)
        if model is None:
            from transformers import Dinov2Model

            model = Dinov2Model.from_pretrained(model_id)
        self.model = model
        self.model.eval()
        self.dim = int(self.model.config.hidden_size)
        self.blocks = [BlockSpec("dinov2_cls", 0, self.dim, 1.0)]

    @classmethod
    def random_init(cls, num_hidden_layers: int = 2) -> "BaselineDeepExtractor":
        """Arquitetura real do DINOv2 com pesos aleatórios, construída localmente.

        Para ambientes sem acesso ao repositório de pesos: permite subir e demonstrar
        o sistema inteiro sem rede. A versão do descritor carrega o aviso, e é ela que
        vai para o `index_state`, de modo que um índice construído assim fica
        **obsoleto** ao trocar pelos pesos reais — a consulta falha com 409 em vez de
        reaproveitar vetores sem significado. Nenhum resultado experimental deve ser
        obtido neste modo.
        """
        from transformers import Dinov2Config, Dinov2Model

        model = Dinov2Model(
            Dinov2Config(
                hidden_size=DIM, num_hidden_layers=num_hidden_layers,
                num_attention_heads=12, intermediate_size=DIM * 2,
                image_size=IMAGE_SIZE, patch_size=14,
            )
        )
        extractor = cls(model=model)
        extractor.version = "dinov2-random-NOT-PRETRAINED"
        return extractor

    def preprocess(self, image_bgr: np.ndarray) -> torch.Tensor:
        """BGR uint8 -> tensor (1, 3, 224, 224) normalizado.

        O DINOv2 espera RGB. Alimentá-lo com BGR degradaria a recuperação sem erro
        visível, portanto a conversão é explícita e coberta por teste.
        """
        import cv2

        rgb = cv2.cvtColor(np.ascontiguousarray(image_bgr), cv2.COLOR_BGR2RGB)

        height, width = rgb.shape[:2]
        scale = SHORTEST_EDGE / float(min(height, width))
        resized = cv2.resize(
            rgb, (max(IMAGE_SIZE, int(round(width * scale))),
                  max(IMAGE_SIZE, int(round(height * scale)))),
            interpolation=cv2.INTER_CUBIC,
        )
        top = (resized.shape[0] - IMAGE_SIZE) // 2
        left = (resized.shape[1] - IMAGE_SIZE) // 2
        cropped = resized[top:top + IMAGE_SIZE, left:left + IMAGE_SIZE]
        arr = cropped.astype(np.float32) / 255.0
        arr = (arr - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(
            IMAGENET_STD, dtype=np.float32
        )
        return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)

    def extract(self, image_bgr: np.ndarray) -> np.ndarray:
        """Token CLS da última camada: a representação global da imagem."""
        with torch.inference_mode():
            output = self.model(pixel_values=self.preprocess(image_bgr))
            cls = output.last_hidden_state[:, 0, :]
        return np.ascontiguousarray(cls.squeeze(0).cpu().numpy(), dtype=np.float32)

    def warmup(self) -> None:
        """Descarta a primeira inferência, cuja inicialização tardia do PyTorch
        contaminaria as medições de latência do experimento."""
        self.extract(np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8))
