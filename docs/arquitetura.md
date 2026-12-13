# Arquitetura do Sistema — Recuperação de Informação por Imagem

**Projeto da Unidade III — TAD0018 Processamento Digital de Imagens — ADS/EAJ/UFRN**
**Papel:** Arquiteto de Software
**Versão:** 1.0 — 13/12/2026

---

## 1. Intenção

Construir um sistema cliente-servidor de recuperação de imagens por similaridade
visual (CBIR) no qual o usuário submete uma imagem de consulta e recebe uma lista
ordenada de imagens visualmente relacionadas, pertencentes a uma coleção previamente
indexada.

O sistema deve expor **duas** pipelines de representação sobre a **mesma** infraestrutura
de indexação e recuperação, de modo que a comparação experimental entre elas seja
controlada — isto é, que a diferença observada nos resultados seja atribuível à
representação, e não a diferenças de armazenamento, de métrica ou de transporte.

### Por que esta arquitetura

A restrição dominante não é técnica, é temporal: o sistema precisa estar funcional e
demonstrável em menos de 24 horas, e dois dos três componentes de extração de
características são de responsabilidade de outros integrantes, ainda não entregues.

Logo, a arquitetura é organizada em torno de **uma única costura bem definida** — a
interface de extração de características. Tudo acima dela (servidor, índice,
metadados, cliente, instrumentação) é construído e validado de forma independente,
com implementações base substituíveis. Isso transforma uma dependência bloqueante em
uma dependência assíncrona.

---

## 2. Objetivos, não-objetivos e anti-objetivos

### Objetivos

| # | Objetivo |
|---|---|
| O1 | Sistema cliente-servidor funcional, com fronteira HTTP real e observável |
| O2 | Duas pipelines de extração intercambiáveis sob interface única |
| O3 | Indexação e recuperação por similaridade via FAISS, exata como linha de base |
| O4 | Consistência garantida entre a extração de indexação e a de consulta |
| O5 | Instrumentação suficiente para o experimento de desempenho e escalabilidade |
| O6 | Documentação que permita instalar, executar e usar o sistema sem assistência |

### Não-objetivos

- Treinamento ou ajuste fino do DINOv2 (o enunciado dispensa explicitamente).
- Autenticação, multiusuário, controle de acesso.
- Persistência transacional ou tolerância a falhas.
- Implantação em nuvem, conteinerização obrigatória, CI/CD.
- Otimização de latência além do necessário para caracterizá-la.

### Anti-objetivos

Condições que caracterizariam fracasso **mesmo com o sistema tecnicamente operante**:

- **A1 — Fronteira cliente-servidor fictícia.** Um monólito que apenas simula
  separação (ex.: UI e lógica no mesmo processo sem contrato HTTP) descumpre o RN01 em
  substância, ainda que o aparente cumprir. É o motivo da rejeição de Streamlit (§5.5).
- **A2 — Inconsistência silenciosa entre indexação e consulta.** Se a consulta
  extrair características sob parâmetros diferentes dos usados na indexação, o sistema
  continua retornando listas ordenadas e plausíveis, porém incorretas. Falha sem
  sintoma é pior que falha com sintoma.
- **A3 — Acoplamento que impeça ablação.** Se o vetor tradicional for um bloco
  anônimo de floats, os experimentos dos outros dois papéis exigem reextração completa
  da coleção a cada variação — custo proibitivo no prazo disponível.
- **A4 — Comparação não controlada.** Qualquer diferença entre as duas abordagens que
  não seja a representação (métrica distinta, índice distinto, pré-processamento
  distinto) invalida a conclusão experimental.

---

## 3. Restrições

| # | Restrição | Origem |
|---|---|---|
| R1 | Arquitetura cliente-servidor | RN01 |
| R2 | FAISS para indexação e recuperação | RN02 |
| R3 | DINOv2 pré-treinado na abordagem profunda | RN05 |
| R4 | Abordagem tradicional com segmentação → representação → descrição | RN03, RN04 |
| R5 | Representações das duas abordagens compatíveis com indexação vetorial | RN06 |
| R6 | Extração de consulta consistente com a de indexação | RN07 |
| R7 | Prazo de entrega: 14/12/2026, 12h | Enunciado §4 |
| R8 | Artefatos em .zip ≤ 15 MB (base de imagens pode ir por link) | Enunciado §4 |
| R9 | Execução em CPU, sem GPU | Recurso disponível |
| R10 | Extratores tradicional e profundo produzidos por outros integrantes | Divisão de papéis |

---

## 4. Abordagens consideradas

A decisão arquitetural central, dada R7 e R10, foi **como lidar com a dependência dos
extratores ainda não entregues**.

### Abordagem A — Esperar e integrar

O servidor só é construído quando o código dos extratores estiver disponível.

*Troca:* mínimo retrabalho e nenhum código descartado. Em contrapartida, o caminho
crítico do projeto passa a depender integralmente de terceiros, e o experimento do
Arquiteto fica bloqueado — sem vetores, não há índice a medir. Risco de não haver
sistema para demonstrar. **Rejeitada.**

### Abordagem B — Contrato e esqueleto com stubs

Publica-se a interface de extração e o contrato REST imediatamente; o servidor sobe
completo com extratores substitutos que devolvem vetores aleatórios de dimensionalidade
correta.

*Troca:* desbloqueia o Arquiteto por completo — latência de busca, throughput, consumo
de memória e tamanho de índice dependem de *N*, da dimensionalidade, do tipo de índice
e de *k*, **não do conteúdo dos vetores**. O experimento inteiro pode ser executado
antes da entrega dos extratores reais. Em contrapartida, o sistema não é demonstrável
de ponta a ponta: não há recuperação semanticamente válida, apenas infraestrutura.

### Abordagem C — Contrato, esqueleto e implementações base próprias

Abordagem B, acrescida de uma implementação base de cada extrator, escrita pelo
Arquiteto, deliberadamente simples e substituível.

*Troca:* custo adicional estimado em ~80 linhas e ~1h30. Em contrapartida, garante
sistema demonstrável independentemente de terceiros, e as implementações base passam a
servir como linha de comparação nos relatórios dos outros dois papéis. O risco é
divergência de escopo — mitigado por marcar as implementações como `baseline` e manter
a interface imutável.

### Decisão

**Abordagem C.** É a única que satisfaz O1 sem depender de entrega externa, e seu custo
marginal sobre B é pequeno comparado ao risco que elimina. As implementações base são
substituídas conforme os engenheiros publicarem as suas; a interface não muda.

---

## 5. Decisões arquiteturais

### 5.1 Linguagem e framework do servidor — Python 3.11 + FastAPI + Uvicorn

FAISS e DINOv2 são nativos em Python. Qualquer outra linguagem no servidor exigiria uma
ponte entre processos para a extração e a busca, acrescentando serialização,
gerenciamento de processos e uma fonte de latência difícil de atribuir — justamente a
variável que o experimento do Arquiteto precisa medir com precisão.

FastAPI especificamente por três razões: suporte nativo a `multipart/form-data`
(necessário para upload de imagem), geração automática de OpenAPI (que serve como
documentação executável do contrato, útil para os outros dois integrantes), e middleware
de requisição trivial de instrumentar (§7.4).

### 5.2 Duas pipelines sob uma interface — `FeatureExtractor`

```python
class FeatureExtractor(Protocol):
    name: str              # "traditional" | "deep"
    dim: int               # dimensionalidade do vetor produzido
    version: str           # identificador semântico do descritor

    def extract(self, image_bgr: np.ndarray) -> np.ndarray:
        """Recebe imagem BGR (OpenCV). Devolve vetor float32 de shape (dim,).
        Determinística: a mesma entrada produz sempre a mesma saída."""
```

Esta é a única costura do sistema. Consequências deliberadas:

- A mesma função `extract` é chamada na indexação e na consulta. Não existem dois
  caminhos de código para manter em sincronia — **o RN07 é satisfeito por construção,
  não por disciplina** (ver A2).
- Os engenheiros desenvolvem contra a interface, não contra o servidor. Não há
  necessidade de coordenação além deste contrato.
- O servidor não conhece nada sobre segmentação, momentos ou transformers.

### 5.3 Índice vetorial — dois índices FAISS separados

As duas abordagens produzem vetores de dimensionalidades distintas (~150-d tradicional,
768-d DINOv2), portanto não podem compartilhar um índice. Dois índices independentes,
selecionados pelo parâmetro `approach` da consulta.

**Configuração de linha de base:** `IndexIDMap2` envolvendo `IndexFlatIP`, sobre vetores
L2-normalizados.

Justificativa em três partes:

1. Com vetores L2-normalizados, o produto interno é matematicamente idêntico à
   similaridade de cosseno. Métrica única para as duas abordagens — exigência de A4.
2. `IndexFlatIP` é exaustivo, portanto exato: não há perda por aproximação. Serve como
   verdade de referência contra a qual os índices aproximados são comparados.
3. `IndexIDMap2` desacopla o identificador da imagem da sua posição interna no índice,
   permitindo remoção e reindexação sem invalidar os metadados do SQLite.

`IndexIVFFlat` (com `nlist ≈ √N`) e `IndexHNSWFlat` (`M=32`) **não** são a configuração
de produção: entram como *variáveis independentes* do experimento de escalabilidade
(§7.2), para caracterizar a troca entre exatidão e velocidade.

### 5.4 Metadados — SQLite

Volume máximo da ordem de 10⁴ registros, acesso local, sem concorrência de escrita
significativa. SQLite é suficiente, não requer processo servidor, e — relevante para R8 —
é um único arquivo que acompanha o .zip de entrega. Postgres acrescentaria uma
dependência de instalação ao RN08 sem benefício correspondente.

Esquema:

```sql
CREATE TABLE images (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    sha256       TEXT    NOT NULL UNIQUE,   -- deduplicação de ingestão
    filename     TEXT    NOT NULL,
    path         TEXT    NOT NULL,          -- relativo a data/collection/
    label        TEXT,                      -- ground truth, quando disponível
    width        INTEGER NOT NULL,
    height       INTEGER NOT NULL,
    created_at   TEXT    NOT NULL
);

CREATE TABLE index_state (
    approach            TEXT PRIMARY KEY,   -- "traditional" | "deep"
    descriptor_version  TEXT NOT NULL,
    dim                 INTEGER NOT NULL,
    index_type          TEXT NOT NULL,
    n_vectors           INTEGER NOT NULL,
    built_at            TEXT NOT NULL
);
```

A tabela `index_state` existe por causa de A2. Se um engenheiro alterar o descritor, a
`descriptor_version` registrada no índice deixa de corresponder à do extrator carregado,
e o servidor **recusa a consulta com erro explícito** em vez de devolver resultados
ordenados e errados.

### 5.5 Cliente — página única estática (HTML + CSS + JS, `fetch`)

Alternativa considerada e rejeitada: **Streamlit**. Seria mais rápido de escrever, mas
executa a lógica de interface no mesmo processo do servidor, dissolvendo a fronteira
cliente-servidor. Como essa fronteira é precisamente a evidência do RN01 e o objeto do
experimento de desempenho, a economia de tempo custaria o requisito. Ver A1.

Alternativa considerada e rejeitada: **React + Vite**. Qualidade superior de
desenvolvimento, custo incompatível com R7.

O cliente é deliberadamente burro: envia a imagem, recebe identificadores e escores,
renderiza miniaturas em ordem. **Não recebe vetores de características** — decisão que
reduz o payload em duas ordens de magnitude e mantém a representação como detalhe
interno do servidor.

### 5.6 Ingestão em lote por CLI, incremental por API

Indexar 7200 imagens uma a uma por HTTP acrescentaria overhead de rede irrelevante ao
problema e mediria a coisa errada. Portanto:

- `scripts/index_collection.py` — ingestão em lote, acesso direto ao índice e ao banco.
  Usado para construir a coleção e para montar os cenários de volume do experimento.
- `POST /images` — ingestão incremental, atende ao RF01 pela via cliente-servidor.

Ambos chamam exatamente o mesmo código de ingestão; a CLI apenas contorna a camada HTTP.

### 5.7 Descritor tradicional em blocos nomeados

O vetor tradicional é a concatenação de blocos identificados, com mapa de índices
persistido em `blocks.json`:

| Bloco | Dims | Invariâncias |
|---|---|---|
| Momentos de Hu (log-transformados, sinal de φ₇ preservado) | 7 | translação, rotação, escala |
| Invariantes afins de momento (Flusser I₁–I₄) | 4 | transformação afim, inclui cisalhamento |
| Geometria métrica: circularidade, solidez, extensão, razão de aspecto, excentricidade | 5 | translação, rotação |
| Descritores de Fourier do contorno (magnitude normalizada) | 16 | translação, rotação, escala, ponto inicial |
| Textura na máscara: LBP uniforme + Haralick GLCM | ~20 | nenhuma, por projeto |
| Cor na máscara: histograma HSV marginal | 96 | rotação, escala |

Três decisões embutidas:

1. **φ₇ com sinal.** Os sete momentos de Hu são invariantes a similaridade; φ₇ adicionalmente
   troca de sinal sob espelhamento. Como espelhamento integra o experimento do Engenheiro
   de PDI, descartar o sinal eliminaria a única pista de reflexão disponível no bloco.
2. **Transformação logarítmica obrigatória.** A faixa dinâmica dos momentos de Hu abrange
   ~12 ordens de magnitude (φ₁ ~ 10⁻¹, φ₇ ~ 10⁻¹³). Sem `h' = -sign(h)·log₁₀(|h|+ε)`, os
   momentos de ordem superior são aniquilados por qualquer normalização subsequente.
3. **Invariantes afins acrescentados.** Hu é invariante a similaridade, **não** a
   transformação afim geral — falha sob cisalhamento, que o enunciado exige investigar.
   Os invariantes de Flusser derivam dos mesmos momentos centrais a custo marginal
   desprezível e cobrem a lacuna.

**Normalização por bloco, não global.** Com z-score global, os 96 dims de cor dominariam
os 7 de Hu e o cosseno degeneraria em busca por histograma de cor. O pipeline é:
z-score por dimensão → L2 por bloco → peso por bloco → concatenação → L2 global.

Os parâmetros do z-score e os pesos são **artefato do índice**, persistidos em
`scaler.json`, carregados na consulta. É a materialização do RN07 e a defesa contra A2.
O mapa de blocos existe para permitir ablação sem reextração (ver A3).

### 5.8 Base de imagens — COIL-100

Escolha: **COIL-100** — 100 objetos, 72 ângulos de rotação cada, 7200 imagens.

Três justificativas, uma por papel:

- **Recuperação de Informação:** o ground truth de relevância é derivável sem anotação
  manual — duas imagens são relevantes entre si se correspondem ao mesmo objeto. Sem
  isso, calcular precisão, revocação ou mAP exigiria rotulagem manual incompatível com R7.
- **Processamento Digital de Imagens:** a variação de pose está embutida na base, o que
  fornece condição experimental natural para o estudo de invariância à rotação.
- **Arquitetura:** 7200 imagens dão extensão suficiente à curva de escalabilidade sem
  recurso a *data augmentation* sintética.

**Limitação reconhecida:** o fundo é controlado e uniforme, o que torna a segmentação
substancialmente mais fácil que em condições naturais e, portanto, favorece
artificialmente a abordagem tradicional. Isso deve constar como limitação nos três
relatórios. Mitigação, se o tempo permitir: um subconjunto do Caltech-101 como segunda
condição experimental, com fundo heterogêneo.

---

## 6. Componentes e fluxo de informação

### 6.1 Componentes

| # | Componente | Responsabilidade | Tecnologia |
|---|---|---|---|
| C1 | Cliente web | Upload, seleção de abordagem e de *k*, exibição ordenada | HTML/CSS/JS |
| C2 | API | Contrato HTTP, validação, orquestração, instrumentação | FastAPI/Uvicorn |
| C3 | Serviço de extração | Seleção e invocação do extrator | Python |
| C4 | Extrator tradicional | Segmentação → representação → descrição | OpenCV, scikit-image |
| C5 | Extrator profundo | Embedding DINOv2 | PyTorch, transformers |
| C6 | Serviço de índice | Carga, adição, busca, persistência | FAISS |
| C7 | Repositório de metadados | Identidade, rótulos, proveniência | SQLite |
| C8 | Armazenamento de imagens | Originais e miniaturas | Sistema de arquivos |
| C9 | Harness de experimentos | Carga, coleta de métricas, análise | httpx, psutil, pandas |

C4 e C5 implementam a interface de C3 e são os pontos de substituição.

### 6.2 Fluxo de indexação

```
C1 ──POST /images (multipart)──► C2
                                  │ valida tipo e tamanho
                                  │ sha256 ─► C7 (dedupe)
                                  ├─► C8  grava original + miniatura
                                  │ cv2.imdecode ─► ndarray BGR
                                  ├─► C3 ─► C4  extract() ─► vetor 150-d ─┐
                                  │      └─► C5  extract() ─► vetor 768-d ─┤
                                  │                   normaliza (scaler)   │
                                  ├─► C6  add_with_ids nos dois índices ◄──┘
                                  ├─► C7  INSERT images, UPDATE index_state
                                  └─► 201 {id, sha256, indexed: [...]}
```

Uma imagem é indexada nas **duas** abordagens na ingestão. Indexar sob demanda
introduziria assimetria de estado entre os índices e violaria A4.

### 6.3 Fluxo de consulta

```
C1 ──POST /search (multipart: image, approach, k)──► C2
                                                      │ cv2.imdecode
                                                      ├─► C3  MESMA extract() da indexação
                                                      │        normaliza com scaler persistido
                                                      │        verifica descriptor_version
                                                      ├─► C6  index.search(q, k) ─► (ids, scores)
                                                      ├─► C7  SELECT metadados por id
                                                      └─► 200 JSON ordenado por score desc
C1 ◄── renderiza ranking, GET /images/{id}/thumb por resultado
```

O passo de verificação de `descriptor_version` é a implementação de A2: divergência
resulta em HTTP 409 com mensagem explícita, nunca em resultado silenciosamente inválido.

### 6.4 Formatos de dados e comunicação

| Fronteira | Formato | Justificativa |
|---|---|---|
| C1 → C2, envio de imagem | `multipart/form-data` | Evita o custo de ~33% da codificação base64 |
| C1 ↔ C2, parâmetros e respostas | `application/json` | Legível, depurável, nativo ao navegador |
| C2 ↔ C3, imagem | `np.ndarray` BGR, uint8, em memória | Formato nativo do OpenCV; sem serialização |
| C3 ↔ C6, vetores | `np.ndarray` float32, C-contíguo, shape (n, dim) | Requisito do FAISS; evita cópia |
| Persistência do índice | `faiss.write_index` → `.faiss` | Serialização nativa |
| Persistência da normalização | `scaler.json`, `blocks.json` | Legível e versionável em Git |
| Métricas do experimento | CSV | Consumo direto por pandas |

**Vetores de características nunca cruzam a fronteira HTTP para o cliente.** São detalhe
interno do servidor (§5.5).

---

## 7. Desenho experimental — Arquiteto de Software

**Objetivo:** caracterizar o desempenho e a escalabilidade do sistema em função do
volume de imagens indexadas, identificando o gargalo dominante, as condições de
funcionamento e os limites de operação sob os recursos computacionais disponíveis.

### 7.1 Hipótese

Em CPU, o tempo de extração de características domina a latência de consulta por uma ou
mais ordens de magnitude em relação ao tempo de busca no índice, para todo *N* ≤ 7200.
Em consequência, o gargalo do sistema é a **extração**, não o FAISS, e a latência de
consulta é aproximadamente **constante em relação a *N***, enquanto o consumo de memória
cresce linearmente.

A hipótese é falsificável: se a busca dominar, ou se a latência crescer com *N* na
configuração exaustiva, ela é rejeitada.

### 7.2 Variáveis independentes

| Variável | Níveis |
|---|---|
| Volume indexado *N* | 100, 500, 1000, 2500, 5000, 7200 |
| Abordagem | tradicional (~150-d), profunda (768-d) |
| Tipo de índice | `IndexFlatIP`, `IndexIVFFlat` (nlist≈√N), `IndexHNSWFlat` (M=32) |
| *k* | 1, 10, 50, 100 |
| Concorrência *c* | 1, 2, 4, 8 requisições simultâneas |

### 7.3 Variáveis dependentes

| Métrica | Unidade | Por que esta métrica |
|---|---|---|
| Latência ponta a ponta, p50/p95/p99 | ms | Percentis, não média: distribuição de latência é assimétrica e a média oculta a cauda |
| Latência decomposta: decode, extract, search, join, serialize | ms | Localiza o gargalo; é o que sustenta ou refuta §7.1 |
| Throughput | req/s | Capacidade sob concorrência |
| Memória residente (RSS) | MB | Limite de operação sob R9 |
| Tamanho do índice em disco | MB | Custo de armazenamento por imagem |
| Tempo de indexação por imagem | ms | Escalabilidade da ingestão, distinta da consulta |

### 7.4 Variáveis controladas

Hardware, sistema operacional e versões de dependências fixos e registrados. Imagem de
consulta idêntica em todas as condições. Coleção construída por subamostragem
determinística (semente fixa) da mesma base. Servidor reiniciado entre blocos.
30 repetições por condição, precedidas de 5 execuções de aquecimento descartadas.

### 7.5 Fontes de ruído e mitigação

> **Confundimento estrutural declarado.** Reconstruir a coleção é caro, portanto as
> condições são agrupadas por *(N, tipo de índice)* e aleatorizadas dentro de cada
> grupo e entre grupos, mas não entre condições de grupos diferentes. Uma perturbação
> da máquina durante um grupo fica, por construção, confundida com o tipo de índice
> daquele grupo. A decomposição de fases é o que permite detectá-la: o tipo de índice
> só pode afetar `search_ms`, de modo que uma inflação em `extract_ms` dentro de um
> único grupo é perturbação externa, nunca propriedade do índice. **Qualquer anomalia
> atribuída a um tipo de índice deve ser confirmada contra `extract_ms` antes de ser
> reportada como achado.**


| Fonte | Mitigação |
|---|---|
| Inicialização tardia do PyTorch na primeira inferência | Aquecimento explícito no `startup`; descarte das 5 primeiras medições |
| Cache de página do sistema operacional | Aquecimento; leitura da mediana, não do mínimo |
| Coletor de lixo do Python | 30 repetições; percentis em vez de média |
| Variação de frequência de CPU e *throttling* térmico | Ordem de execução das condições aleatorizada; registro da temperatura quando disponível |
| Concorrência do cliente de carga competindo por CPU com o servidor | Registro da carga do cliente; *c* tratado como variável, não como constante |

### 7.6 Instrumentação

Middleware FastAPI registra, por requisição, a duração de cada fase em CSV. `psutil`
amostra RSS do processo servidor. O harness de carga usa `httpx` com
`ThreadPoolExecutor`. Análise e gráficos em pandas e matplotlib.

### 7.7 Critérios de interpretação

A escalabilidade será considerada adequada se a latência p95 de consulta permanecer
dentro da mesma ordem de magnitude entre *N*=100 e *N*=7200 na configuração exaustiva, e
se o crescimento de memória for compatível com `N × dim × 4 bytes` mais o *overhead* do
tipo de índice. Desvios serão investigados e reportados como limitação.

---

## 8. Rastreabilidade de requisitos

| Req. | Evidência |
|---|---|
| RF01 | `POST /images` e `scripts/index_collection.py`; contagem em `GET /stats` |
| RF02 | `POST /search` com imagem em `multipart` |
| RF03 | Parâmetro `approach` na requisição; seletor no cliente |
| RF04 | Dois extratores registrados; `GET /stats` lista ambos os índices |
| RF05 | Resposta ordenada por escore decrescente; ordem preservada na renderização |
| RF06 | Parâmetro `k`; campo numérico no cliente |
| RF07 | Resposta inclui `id`, `filename`, `label`, `score`, `thumb_url` |
| RF08 | Consulta não exige que a imagem pertença à coleção; caminho de código idêntico |
| RF09 | `blocks.json` documenta os descritores; `GET /images/{id}/descriptor` expõe o vetor por bloco |
| RN01 | Processos distintos, contrato HTTP, OpenAPI publicado; registros de requisição do experimento |
| RN02 | `GET /stats` reporta tipo de índice e versão do FAISS |
| RN03 | Implementação do extrator tradicional; máscaras intermediárias arquivadas |
| RN04 | `GET /images/{id}/segmentation` devolve a máscara que originou o descritor |
| RN05 | `GET /stats` reporta identificador do modelo DINOv2 e dimensionalidade |
| RN06 | Ambos os índices operam sobre vetores float32 L2-normalizados, métrica única |
| RN07 | Função `extract` única; verificação de `descriptor_version`; HTTP 409 em divergência |
| RN08 | `README.md`, `requirements.txt` com versões fixadas, OpenAPI em `/docs` |

---

## 9. O que fica a cargo dos outros papéis

### Engenheiro de Processamento Digital de Imagens

Implementa `FeatureExtractor` com `name="traditional"`. Livre quanto a técnica de
segmentação, escolha de descritores e composição dos blocos. **Deve** declarar `dim`,
`version` e o mapa `blocks.json`, e manter `extract` determinística. Toda alteração de
descritor exige incremento de `version` — é o que preserva a defesa contra A2.

### Engenheiro de Recuperação de Informação

Livre quanto a tipo de índice, parametrização, métrica de similaridade e critério de
relevância. O serviço de índice (C6) expõe configuração de tipo e parâmetros; a métrica
é negociável, desde que **idêntica entre as duas abordagens** (A4). Normalização
alternativa à L2 exige acordo, por implicar mudança na equivalência produto
interno/cosseno.

### Arquiteto de Software

Mantém o contrato, a camada HTTP, o cliente, a instrumentação e a documentação.
Implementações `baseline` de C4 e C5 serão substituídas conforme entrega, sem alteração
de interface.

---

## 10. Estrutura do repositório

```
cbir/
├── README.md                    # instalação, execução, uso (RN08)
├── requirements.txt             # versões fixadas
├── docs/
│   ├── arquitetura.md           # este documento
│   └── diagramas/               # UML: componentes, sequência
├── server/
│   ├── main.py                  # FastAPI, rotas, middleware de instrumentação
│   ├── extractors/
│   │   ├── base.py              # Protocol FeatureExtractor  ← a costura
│   │   ├── traditional.py       # ← Engenheiro de PDI
│   │   └── deep.py              # ← Engenheiro de PDI
│   ├── index_service.py         # FAISS: carga, adição, busca, persistência
│   ├── repository.py            # SQLite
│   └── config.py
├── client/
│   ├── index.html
│   ├── app.js
│   └── style.css
├── scripts/
│   ├── index_collection.py      # ingestão em lote
│   ├── run_experiment.py        # harness de carga
│   └── analyze.py               # gráficos e tabelas
└── data/
    ├── collection/              # imagens (fora do .zip, ver R8)
    ├── thumbs/
    └── index/                   # .faiss, scaler.json, blocks.json, metadata.db
```

---

## 11. Riscos

| Risco | Impacto | Mitigação |
|---|---|---|
| Extratores não entregues até a apresentação | Alto | Implementações `baseline` próprias (Abordagem C) |
| DINOv2 em CPU inviabilizar a indexação de 7200 imagens no prazo | Alto | Medir sobre subconjunto; reduzir *N* máximo e reportar; `dinov2-small` como alternativa |
| Divergência de interface entre integrantes | Médio | Contrato publicado antes do desenvolvimento; `version` obrigatória |
| Base de imagens indisponível para download | Médio | Confirmar acesso antes de qualquer outro trabalho |
| Limite de 15 MB do SIGAA | Baixo | Base por link, conforme §4 do enunciado |
