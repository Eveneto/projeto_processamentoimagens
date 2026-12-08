# Inspeção automática de superfícies: Processamento de Imagens (3ª VA)

Sistema que identifica defeitos em superfícies de **ímãs cerâmicos (Magnetic Tile Defect Dataset)**
e classifica cada imagem como **superfície normal** ou **superfície com defeito**. Ele detecta
os seguintes defeitos: **porosidade (blowhole)**, **trinca (crack)**, **quebra de borda (break)**,
**desgaste (fray)** e **irregularidade (uneven)**.

Todas as técnicas de processamento foram **implementadas do zero com numpy**: convolução, filtros
gaussiano e da mediana, equalização, Sobel/Prewitt/Roberts/Laplaciano/Canny, FFT 2D (Cooley-Tukey),
filtros no domínio da frequência, Otsu, morfologia, rotulação de componentes conexos, GLCM, LBP,
momentos, k-NN, validação cruzada e métricas. O OpenCV é usado só para ler, redimensionar e
desenhar imagens, e para **validar** as implementações próprias (`validar_implementacoes.py`).

---

## 1. Instalação

Requisitos: Python 3.10 ou superior.

```bash
pip install -r requirements.txt
```

## 2. Base de dados

A base Magnetic Tile Defect (Huang et al., 2020) é pública no GitHub. Ela tem 1344 imagens em
tons de cinza, cada uma com uma máscara binária do defeito:

```bash
git clone --depth 1 https://github.com/abin24/Magnetic-tile-defect-datasets..git data/magnetic_tile
```

| Pasta | Classe | Imagens |
|---|---|---|
| `MT_Free` | normal | 952 |
| `MT_Blowhole` | porosidade | 115 |
| `MT_Break` | quebra de borda | 85 |
| `MT_Crack` | trinca | 57 |
| `MT_Fray` | desgaste | 32 |
| `MT_Uneven` | irregularidade | 103 |

**Observação importante:** os arquivos se chamam `expE_num_N`. A mesma peça física foi fotografada
em até 6 exposições (`E` = 1…6), com números de captura `N` consecutivos. O sistema agrupa essas
fotos por peça (`inspecao/dados.py`, `_agrupar_por_peca`), e a validação cruzada nunca coloca a
mesma peça no treino e no teste (ver a seção 6).

Por padrão, a avaliação usa uma base **balanceada**: as 392 imagens com defeito mais 392 imagens
normais sorteadas com semente fixa. A opção `--todas` usa as 1344 imagens.

Para usar uma **base própria**, organize as imagens assim e passe `--base-propria <pasta>`:

```
minha_base/
  normal/   *.jpg|png
  defeito/  *.jpg|png
  mascaras/ <mesmo_nome>.png   (opcional, usado para Dice/IoU e para rotular as regiões)
```

## 3. Como executar os experimentos

```bash
# (a) Confere as implementações feitas do zero contra o OpenCV/numpy (~1 s)
python main.py validar

# (b) Experimento completo: extrai características, faz a validação cruzada,
#     gera métricas, figuras e o modelo final em resultados/ (~5-8 min com 3 processos)
python main.py avaliar

# (c) Demonstração em uma imagem: mostra a tabela de regiões e a decisão, e salva
#     a figura com todas as etapas em resultados/etapas_<nome>.png
python main.py demo --imagem data/magnetic_tile/MT_Blowhole/Imgs/exp1_num_4727.jpg

# (d) Experimentos complementares para o relatório (ablação e vazamento)
python experimentos.py todos
```

Opções úteis: `--processos N` (paralelismo), `--todas` (base desbalanceada completa),
`--reextrair` (ignora o cache), `--saida <pasta>`, `--semente S`.

> O comando `demo` usa o modelo treinado com **toda** a base. Para imagens da própria base,
> a decisão do demo é otimista; os números de desempenho válidos são os da validação cruzada.

### Arquivos gerados em `resultados/`

| Arquivo | Conteúdo |
|---|---|
| `metricas.json` | Métricas de todos os classificadores, taxas por classe, Dice/IoU, hiperparâmetros, ranking de Fisher |
| `matriz_confusao_*.png` | Matrizes de confusão (regras, k-NN regiões, k-NN imagem, fusão) |
| `curva_roc.png` | Curvas ROC e AUC |
| `fisher_imagem.png`, `fisher_regioes.png` | Características mais discriminantes |
| `distribuicoes_*.png` | Histogramas normal × defeito das melhores características |
| `galeria_vp/vn/fp/fn.png` | Exemplos de acertos e erros, com as regiões desenhadas |
| `experimento_segmentacao.md`, `experimento_vazamento.md` | Tabelas dos experimentos complementares |
| `modelo.pkl`, `caracteristicas.pkl` | Modelo final e cache das características |

---

## 4. Estrutura do código

```
main.py                     linha de comando (demo, extrair, avaliar, validar)
experimentos.py             ablação da segmentação e experimento de vazamento
validar_implementacoes.py   compara as funções próprias com o OpenCV/numpy
inspecao/
  preprocessamento.py  1. ROI, normalização, mediana, gaussiano, equalização, convolução
  bordas.py            2. Sobel, Prewitt, Roberts, Laplaciano, Canny (NMS + histerese)
  frequencia.py        3. FFT/IFFT 2D, passa-baixa gaussiano, rejeita-faixa, espectro
  segmentacao.py       4. Otsu, limiar robusto (MAD), erosão/dilatação, componentes conexos
  caracteristicas.py   5. geometria, intensidade, GLCM, LBP, bordas
  classificacao.py     6. regras, k-NN, escore de Fisher, modelo final
  avaliacao.py         7. matriz de confusão, métricas, k-fold agrupado, ROC, Dice/IoU
  pipeline.py          encadeia as etapas (classe Configuracao com todos os parâmetros)
  dados.py             leitura da base e agrupamento por peça
  visualizacao.py      figuras
```

## 5. Etapas e justificativas

![Etapas](resultados/etapas_trinca.png)

**1. Pré-processamento** (`preprocessamento.py`)
- **Região de interesse (ROI):** muitas fotos têm faixas escuras nas laterais (fundo fora da peça).
  O sistema acha as colunas e linhas da borda com média < 0,8 × mediana e as substitui pela
  coluna/linha válida mais próxima. Sem isso, as faixas viravam "defeitos" enormes.
- **Normalização por percentis (1%–99%):** as 6 exposições têm brilhos muito diferentes; levar
  todas para [0, 1] torna os limiares comparáveis. Os percentis ignoram pixels saturados.
- **Mediana 3×3:** remove ruído impulsivo e preserva bordas. A 5×5 apagava trincas finas
  (cerca de 2 px depois do redimensionamento para 256×256).
- **Gaussiano σ = 1 (separável):** atenua o ruído de alta frequência antes das derivadas.
- **Equalização de histograma:** usada na textura (GLCM), para que a matriz de coocorrência
  dependa da estrutura e não do brilho global.

**2. Detecção de bordas** (`bordas.py`)
- **Sobel:** a magnitude do gradiente na fronteira de cada região mede a nitidez do contorno.
  Poros e trincas têm bordas abruptas; sombreados têm bordas suaves. É a característica de região
  mais discriminante (escore de Fisher).
- **Laplaciano:** resposta de 2ª derivada. É positiva e forte dentro de buracos e trincas escuras.
- **Canny (NMS + histerese):** densidade de bordas da imagem e das regiões.

**3. Domínio da frequência** (`frequencia.py`), com FFT 2D própria (radix-2) e preenchimento por
reflexão até potência de 2:
- **Passa-baixa gaussiano** (D0 = 0,012·N): estima o **fundo** (iluminação irregular).
- **Rejeita-faixa direcional:** a textura normal tem **listras verticais**, que aparecem no
  espectro como uma linha horizontal pelo centro. O filtro atenua essa faixa e preserva as
  baixas frequências. Com isso, a cobertura das trincas sobe de 0,79 para 0,95
  (ver `experimento_segmentacao.md`).
- **Resíduo = (imagem sem listras) − fundo:** equivale a um passa-alta. Os defeitos aparecem
  como valores negativos (mais escuros que o entorno).
- **Características espectrais:** energia em bandas baixa/média/alta, anisotropia e entropia.

**4. Segmentação** (`segmentacao.py`)
- Mapa de escuridão `e = max(−resíduo, 0)` e limiar
  `T = max(Otsu(e), −mediana + 3·1,4826·MAD, 0,06)`. O Otsu separa as populações quando há defeito;
  o termo robusto (MAD) e o mínimo fixo evitam segmentar a textura quando não há defeito.
- **Fechamento 5×5:** une fragmentos de trincas. **Abertura por área** (descarta componentes com
  menos de 12 px): remove ruído. A abertura 3×3 foi descartada porque apagava trincas finas.
- **Rotulação de componentes conexos** (vizinhança 8, union-find): cada componente vira uma
  **região candidata**. A segmentação é ajustada para alta sensibilidade, e a decisão final fica
  com o classificador de regiões.

**5. Extração de características** (`caracteristicas.py`)
- **Por região (19):** área, perímetro (arestas × π/4), circularidade 4πA/P², excentricidade e
  razão de aspecto (momentos centrais), solidez, contraste absoluto/máximo/relativo ao anel
  vizinho e normalizado pelo desvio do resíduo, intensidade, gradiente na borda (absoluto e
  relativo), densidade de bordas, Laplaciano relativo, orientação e distância à borda.
- **Por imagem (49):** intensidade (média, variância, assimetria, curtose, entropia) da imagem e
  do resíduo, percentis da escuridão, **GLCM** (contraste, homogeneidade, energia, entropia,
  correlação), **LBP** uniforme rotação-invariante (histograma, entropia, energia), bordas
  (densidade, magnitude, coerência da orientação), espectro e resumo da segmentação.

**6. Classificação** (`classificacao.py`)
- **Regras (linha de base):** a imagem tem defeito se existir uma região com área ≥ A e contraste
  relativo ≥ C. A e C são escolhidos por busca em grade.
- **k-NN de regiões:** cada região candidata é classificada como defeito ou falso candidato.
  O rótulo de treino vem da máscara real (≥ 30% de sobreposição = defeito). O escore da imagem é a
  maior probabilidade entre suas regiões.
- **k-NN da imagem:** usa as características globais, com seleção das melhores pelo escore de Fisher.
- **Fusão:** média das duas probabilidades.
- O k-NN usa padronização z-score e **voto balanceado** (peso 1/frequência da classe), porque só
  ~10% das regiões candidatas são defeitos. O k é escolhido pela AUC na validação cruzada, e os
  limiares de decisão são calibrados por validação cruzada **interna**, só no treino.

**7. Avaliação** (`avaliacao.py`)
- Validação cruzada 5-fold **estratificada pela classe de defeito e agrupada por peça**.
- Acurácia, precisão, revocação, especificidade, F1, acurácia balanceada, AUC, taxa de detecção
  por tipo de defeito e Dice/IoU da segmentação contra as máscaras reais.

## 6. Resultados

Validação cruzada 5-fold agrupada por peça, em 784 imagens (392 normais e 392 com defeito):

| Classificador | Acurácia | Revocação | Especificidade | F1 | Ac. balanceada | AUC |
|---|---|---|---|---|---|---|
| Regras (área × contraste) | 0,598 | 0,551 | 0,645 | 0,578 | 0,598 | – |
| k-NN regiões | 0,726 | 0,702 | 0,750 | 0,719 | 0,726 | 0,799 |
| k-NN imagem | 0,679 | 0,645 | 0,712 | 0,668 | 0,679 | 0,747 |
| Fusão | 0,722 | 0,742 | 0,702 | 0,727 | 0,722 | 0,800 |

Com a validação cruzada **comum** (sem agrupar por peça), o k-NN chega a 93%. Esse número é
inflado, porque o classificador reconhece a mesma peça em outra exposição
(`resultados/experimento_vazamento.md`). O resultado detalhado e a discussão estão em
`relatorio.md`; os números brutos, em `resultados/metricas.json`.
