# Diagrama de sequência: consulta por similaridade

Fluxo de `POST /search`. A verificação de `descriptor_version` acontece **antes** de
qualquer trabalho: uma divergência entre o descritor que construiu o índice e o
extrator carregado produz erro explícito, nunca um ranking silenciosamente inválido.

```mermaid
sequenceDiagram
  autonumber
  actor U as Usuário
  participant C1 as Cliente web
  participant C2 as API
  participant C3 as Serviço de extração
  participant C6 as Índice FAISS
  participant C7 as Metadados

  U->>C1: escolhe imagem, abordagem e k
  C1->>C2: POST /search (multipart: image, approach, k)

  C2->>C7: get_index_state(approach)
  C7-->>C2: descriptor_version
  alt versão divergente do extrator carregado
    C2-->>C1: 409 com a versão esperada e a encontrada
  else versões coincidem
    C2->>C2: decode_image → ndarray BGR 3 canais
    C2->>C3: featurize(imagem, approach)
    Note over C3: a mesma função usada na indexação (RN07)
    C3->>C3: extract → normaliza com o scaler persistido
    C3-->>C2: float32 (dim,) L2-normalizado
    C2->>C6: search(q, k)
    Note over C6: produto interno = cosseno;<br/>posições com id -1 são filtradas
    C6-->>C2: ids, escores em ordem decrescente
    C2->>C7: get_by_ids(ids)
    C7-->>C2: metadados na ordem do ranking
    C2-->>C1: 200 JSON com rank, id, filename, label, score, thumb_url
    C1->>C2: GET /images/{id}/thumb (por resultado)
    C1-->>U: ranking renderizado na ordem recebida
  end
```

## Fluxo de indexação

```mermaid
sequenceDiagram
  autonumber
  participant Fonte as Cliente ou CLI
  participant C2 as Ingestão
  participant C7 as Metadados
  participant C8 as Disco
  participant C3 as Extração
  participant C6 as Índices

  Fonte->>C2: bytes da imagem, nome, rótulo
  C2->>C2: sha256 dos bytes
  C2->>C7: add_image (deduplica por sha256)
  C7-->>C2: id, criado?
  alt já existia
    C2-->>Fonte: id, created=false, indexed=[]
  else nova
    C2->>C8: grava original e miniatura
    loop para cada abordagem
      C2->>C3: featurize(imagem, abordagem)
      C3-->>C2: vetor normalizado
      C2->>C6: add_with_ids(vetor, [id])
      C2->>C7: set_index_state(abordagem, versão, dim, tipo, n)
    end
    C2-->>Fonte: id, created=true, indexed=[tradicional, profunda]
  end
```

Uma imagem é indexada nas **duas** abordagens na ingestão. Indexar sob demanda
introduziria assimetria de estado entre os índices e invalidaria a comparação
experimental.
