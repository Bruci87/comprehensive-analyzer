# Base de imagens

## Base escolhida: COIL-100

**Columbia Object Image Library (COIL-100).** 7200 imagens coloridas de 100 objetos,
72 poses por objeto, 128×128 px. Os objetos foram colocados sobre uma mesa giratória
contra fundo preto, e a mesa girada em intervalos de 5 graus.

- Página oficial: <https://www.cs.columbia.edu/CAVE/software/softlib/coil-100.php>
- Citação: S. A. Nene, S. K. Nayar e H. Murase. *Columbia Object Image Library
  (COIL-100)*. Technical Report CUCS-006-96, Department of Computer Science,
  Columbia University, fevereiro de 1996.
- Uso restrito a pesquisa não comercial, conforme os termos da página oficial.

### Justificativa da escolha

| Papel | Razão |
|---|---|
| Recuperação de Informação | O ground truth de relevância é derivável sem anotação manual: duas imagens são relevantes entre si quando correspondem ao mesmo objeto. Sem isso, calcular precisão, revocação ou mAP exigiria rotulagem manual. |
| Processamento Digital de Imagens | A variação de pose está embutida na base, fornecendo condição experimental natural para o estudo de invariância à rotação. |
| Arquitetura de Software | 7200 imagens dão extensão suficiente à curva de escalabilidade sem recurso a *data augmentation* sintética. |

### Limitação a declarar nos relatórios

O fundo é controlado, preto e uniforme. Isso torna a segmentação substancialmente mais
fácil do que em condições naturais e, portanto, **favorece artificialmente a abordagem
tradicional**. Conclusões sobre a qualidade relativa das duas abordagens devem ser
qualificadas por essa condição.

Mitigação sugerida, se houver tempo: acrescentar um subconjunto do Caltech-101 como
segunda condição experimental, com fundo heterogêneo e objetos não centralizados.

### Obtenção e preparação

```bash
# 1. Baixar a base processada da página oficial (coil-100.zip, ~125 MB)
# 2. Extrair para data/raw/
# 3. Organizar em um diretório por objeto, para que o rótulo venha do nome do diretório
python -m scripts.organize_coil100 --src data/raw --out data/raw_por_objeto

# 4. Indexar
python -m scripts.index_collection --src data/raw_por_objeto --label-from-dirname --fit-scaler
```

Os arquivos da COIL-100 seguem o padrão `obj<N>__<angulo>.png`. A estrutura esperada por
`--label-from-dirname` é um diretório por objeto:

```
data/raw_por_objeto/
├── obj01/000.png, 005.png, ... 355.png
├── obj02/...
└── obj100/...
```

> A base **não** acompanha o `.zip` de entrega, por exceder o limite de 15 MB do SIGAA.
> Este documento e o `README.md` carregam o link, conforme o §4 do enunciado.

---

## Coleção substituta sintética

O ambiente de desenvolvimento usado para construir este sistema não tem acesso de rede
ao repositório da COIL-100 nem a espelhos dela. Para que o sistema, os testes e o
harness de experimento fossem executáveis e verificáveis sem a base real, foi escrito um
gerador de coleção sintética determinística:

```bash
python -m scripts.make_synthetic_collection --out data/raw --objects 20 --angles 24 --size 128
```

Reproduz o que o sistema precisa da base: um diretório por objeto, várias poses por
objeto, objeto claro sobre fundo escuro e uniforme, e rótulo de relevância derivável do
nome do diretório. Cada objeto combina uma forma (círculo, quadrado, triângulo, estrela,
cruz, hexágono, losango, elipse), uma matiz e uma textura (lisa, listrada, pontilhada),
de modo que os blocos de forma, cor e textura do descritor tradicional sejam todos
exercitados.

**Diferenças em relação à COIL-100, que invalidam conclusões sobre qualidade de
recuperação baseadas apenas nela:**

| Aspecto | COIL-100 | Coleção sintética |
|---|---|---|
| Natureza das poses | Rotação de mesa giratória (3D) | Rotação no plano (2D) |
| Perspectiva e auto-oclusão | Presentes | Ausentes |
| Textura real, reflectância | Presentes | Padrões geométricos regulares |
| Ruído de sensor | Presente | Ruído uniforme sintético no fundo |

A coleção sintética serve para **verificar o sistema**, não para avaliar as abordagens.
Os resultados experimentais dos três relatórios devem ser obtidos sobre a COIL-100.
