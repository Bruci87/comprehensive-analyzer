# Diagrama de componentes

Componentes do sistema e os formatos de dados que trafegam entre eles. A fronteira
entre C1 e C2 é HTTP (RN01); as demais são chamadas em processo.

```mermaid
flowchart LR
  subgraph cliente["Processo cliente"]
    C1["C1 · Cliente web<br/>HTML, CSS, JS"]
  end

  subgraph servidor["Processo servidor"]
    C2["C2 · API<br/>FastAPI / Uvicorn"]
    C3["C3 · Serviço de extração"]
    C4["C4 · Extrator tradicional<br/>OpenCV, scikit-image"]
    C5["C5 · Extrator profundo<br/>DINOv2"]
    C6["C6 · Serviço de índice<br/>FAISS"]
    C7["C7 · Metadados<br/>SQLite"]
  end

  C8["C8 · Imagens<br/>sistema de arquivos"]
  C9["C9 · Harness de experimento<br/>httpx, psutil, pandas"]

  C1 -- "multipart/form-data (imagem)<br/>application/json (parâmetros)" --> C2
  C2 -- "application/json<br/>ids, escores, rótulos<br/>nunca vetores" --> C1
  C2 -- "ndarray BGR uint8" --> C3
  C3 --> C4
  C3 --> C5
  C4 -- "float32 (144,)" --> C3
  C5 -- "float32 (768,)" --> C3
  C3 -- "float32 C-contíguo<br/>L2-normalizado" --> C6
  C6 -- "ids int64, escores float32" --> C2
  C2 <-- "linhas de metadados" --> C7
  C2 <-- "bytes PNG / JPEG" --> C8
  C9 -- "HTTP, mesma fronteira do cliente" --> C2
  C2 -- "CSV de fases por requisição" --> C9

  classDef seam stroke-width:3px
  class C3 seam
```

**C3 é a única costura do sistema.** C4 e C5 implementam o mesmo protocolo
`FeatureExtractor` e são os pontos de substituição pelos extratores dos outros dois
papéis; nada acima de C3 conhece segmentação, momentos ou transformers.
