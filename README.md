# Link dos slides e relatório:
Slide: https://docs.google.com/presentation/d/1A7_n29umIUq2sZXsM86m0luD8kg8TvuTAD6lzd8i_Zg/edit?usp=sharing
Relatorio Silvio G. Bruciaferro: https://docs.google.com/document/d/1sXXD-3tJcDh1Ree0CvqvwFA9IUyV3rk_SevBw7aIItU/edit?usp=sharing
Relatorio Kayron Nilton da S. Gomes: https://onedrive.live.com/:w:/g/personal/0513cf7844b2b81a/IQB-i_dlUpifTrEK2YBmcdNRAbULTMJDjDZqKDKYCbQP--4?rtime=hvF1E0xa30g&redeem=aHR0cHM6Ly8xZHJ2Lm1zL3cvYy8wNTEzY2Y3ODQ0YjJiODFhL0lRQi1pX2RsVXBpZlRyRUsyWUJtY2ROUkFiVUxUTUpEakRacUtES1lDYlFQLS00P2U9WFd6bERB
Relatório Gustavo José A. Guedes: https://docs.google.com/document/d/1c2hF_50vq8b5yUvmCqzfO758GW9ICQtkbAZirRAFYkM/edit?tab=t.0


# Recuperação de Informação por Imagem

Sistema cliente-servidor de recuperação de imagens por similaridade visual. O usuário
fornece uma imagem de consulta e recebe uma lista ordenada de imagens visualmente
relacionadas, pertencentes a uma coleção previamente indexada.

Duas pipelines de representação, intercambiáveis, sobre a mesma infraestrutura de
indexação:

- **Tradicional** — segmentação por Otsu, representação por contorno e máscara,
  descrição por momentos de Hu, invariantes afins de Flusser, geometria métrica,
  descritores de Fourier, LBP, GLCM e histogramas HSV (144 dimensões).
- **Profunda** — embedding do token CLS do DINOv2 pré-treinado, sem treino nem ajuste
  fino (768 dimensões).

As duas alimentam o FAISS sob a mesma métrica, para que qualquer diferença observada
nos resultados seja atribuível à representação, e não ao mecanismo de recuperação.

> **Projeto da Unidade III — TAD0018 Processamento Digital de Imagens — ADS/EAJ/UFRN**
> Documento de arquitetura: [`docs/arquitetura.md`](docs/arquitetura.md) ·
> Diagramas: [componentes](docs/diagramas/componentes.md),
> [sequência](docs/diagramas/sequencia-consulta.md)

---

## Instalação

Pré-requisitos: Python 3.11 ou superior (validado em 3.13) e cerca de 3 GB de disco
para as dependências do PyTorch. Não é necessária GPU.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Na primeira execução, os pesos do DINOv2 (`facebook/dinov2-base`, ~350 MB) são
baixados automaticamente do Hugging Face e ficam em cache local. É necessário acesso
à internet **apenas** nessa primeira vez.

## Base de imagens

A coleção usada é a **COIL-100** (Columbia Object Image Library): 7200 imagens de 100
objetos, 72 poses cada.

- Download: <https://www.cs.columbia.edu/CAVE/software/softlib/coil-100.php>
- Proveniência, justificativa da escolha e limitações:
  [`docs/base-de-imagens.md`](docs/base-de-imagens.md)

A base **não acompanha** o arquivo de entrega, por exceder o limite de 15 MB do SIGAA.

Organize-a em um diretório por objeto, para que o rótulo de relevância venha do nome
do diretório:

```
data/raw/
├── obj01/000.png, 005.png, ... 355.png
├── obj02/...
└── obj100/...
```

Sem acesso à base, há um gerador de coleção sintética com a mesma estrutura, para
verificar a instalação:

```bash
python -m scripts.make_synthetic_collection --out data/raw --objects 20 --angles 24
```

## Execução

**1. Indexar a coleção.** A primeira indexação ajusta os parâmetros de normalização e
constrói os dois índices:

```bash
python -m scripts.index_collection --src data/raw --label-from-dirname --fit-scaler
```

**2. Subir o servidor:**

```bash
uvicorn server.main:app --host 127.0.0.1 --port 8000
```

**3. Abrir <http://127.0.0.1:8000>.**

A documentação interativa da API fica em <http://127.0.0.1:8000/docs>.

## Uso

Na interface: escolha uma imagem (arraste ou clique), selecione a abordagem, defina
quantos resultados quer e busque. Os resultados vêm ordenados por similaridade de
cosseno, com o escore ao lado de cada um. **A imagem de consulta não precisa pertencer
à coleção.**

Na abordagem tradicional, clicar num resultado abre a máscara de segmentação que
gerou os seus descritores.

### Rotas

| Método | Rota | Para quê |
|---|---|---|
| `GET` | `/health` | Disponibilidade |
| `GET` | `/stats` | Volume, dimensionalidade, tipo de índice, versão dos descritores |
| `POST` | `/images` | Acrescenta uma imagem à coleção |
| `POST` | `/search` | Consulta por similaridade |
| `GET` | `/images/{id}` | Imagem original |
| `GET` | `/images/{id}/thumb` | Miniatura |
| `GET` | `/images/{id}/segmentation` | Máscara que alimentou os descritores |
| `GET` | `/images/{id}/descriptor` | Descritores numéricos, por bloco |

```bash
curl -s -F "image=@consulta.png" -F "approach=deep" -F "k=10" \
     http://127.0.0.1:8000/search | python -m json.tool
```

## Testes

```bash
pytest -q                          # suíte completa
pytest -q -m requires_network      # exige acesso ao Hugging Face
```

Os testes marcados `requires_network` baixam os pesos reais do DINOv2 e confirmam o
pré-processamento próprio contra o `AutoImageProcessor` oficial.

## Experimento

Caracteriza desempenho e escalabilidade em função do volume indexado, medindo pela
mesma fronteira HTTP que o cliente usa:

```bash
python -m scripts.run_experiment --src data/raw --out data/results.csv
python -m scripts.analyze --in data/results.csv --outdir docs/figuras
```

O harness reconstrói a coleção em cada nível de volume, reinicia o servidor, descarta
repetições de aquecimento e executa as condições em ordem aleatorizada por semente
registrada. Cada linha do CSV carrega o transporte e a versão do descritor profundo
que a produziram, e `scripts/analyze.py` escreve `docs/figuras/PROVENIENCIA.md`
declarando as condições em que os números foram colhidos.

> As figuras versionadas em `docs/figuras/` foram produzidas **neste repositório, em
> modo offline, com pesos aleatórios** e sobre a coleção sintética — leia
> `docs/figuras/PROVENIENCIA.md` antes de citar qualquer valor absoluto. Para
> resultados citáveis, rode o comando acima com os pesos pré-treinados e a COIL-100. Variáveis, métricas e critérios de interpretação estão no §7 de
[`docs/arquitetura.md`](docs/arquitetura.md).

Para uma grade reduzida:

```bash
python -m scripts.run_experiment --src data/raw --out data/results.csv \
  --volumes 100 500 1000 --index-types IndexFlatIP --ks 1 10 --concurrencies 1 --reps 10
```

## Empacotamento da entrega

```bash
python -m scripts.make_release --out entrega.zip
```

Exclui a coleção de imagens, os índices e artefatos de desenvolvimento, de modo a
caber no limite de 15 MB do SIGAA.

## Modo offline

Em ambientes sem acesso ao Hugging Face, o sistema sobe com a arquitetura do DINOv2 e
pesos aleatórios:

```bash
CBIR_DEEP_OFFLINE=1 uvicorn server.main:app
```

Serve **apenas** para verificar a instalação e demonstrar o fluxo. A versão do
descritor passa a ser `dinov2-random-NOT-PRETRAINED`, aparece em `/stats`, e qualquer
índice construído assim é recusado com HTTP 409 ao trocar pelos pesos reais. Nenhum
resultado experimental deve ser obtido neste modo.

## Estrutura

```
server/
├── extractors/base.py           # FeatureExtractor — a única costura do sistema
├── extractors/baseline_*.py     # implementações base, substituíveis
├── context.py                   # estado compartilhado entre servidor e CLI
├── index_service.py             # FAISS
├── ingest.py                    # caminho único entre imagem e vetor indexado
├── repository.py                # SQLite
└── main.py                      # rotas e instrumentação
client/                          # interface, consome a API por fetch
scripts/                         # ingestão em lote, experimento, análise, empacotamento
tests/                           # suíte de verificação
docs/                            # arquitetura, base de imagens, diagramas, figuras
```

## Divisão de responsabilidades

| Papel | Responsável por |
|---|---|
| Arquiteto de Software | Arquitetura, contrato HTTP, integração, interface, instrumentação, experimento de desempenho e escalabilidade |
| Engenheiro de PDI | Segmentação, representação, descrição; implementa `FeatureExtractor` |
| Engenheiro de Recuperação de Informação | Indexação vetorial, parâmetros de recuperação, critérios de relevância |

Os extratores em `server/extractors/baseline_*.py` são implementações base do
Arquiteto, substituíveis sem alteração de interface. Toda troca de descritor exige
incremento de `version`: é o que faz o sistema recusar um índice obsoleto em vez de
devolver resultados ordenados e errados.
