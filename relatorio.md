# Sistema de Inspeção Automática de Superfícies por Processamento de Imagens

*Rascunho do relatório: todos os números vêm de `resultados/` e são reproduzíveis com os comandos do README.*

## 1. Introdução

A inspeção visual de peças industriais ainda é feita em grande parte por operadores humanos,
um trabalho cansativo, subjetivo e sujeito a variações entre turnos. Este trabalho apresenta um
sistema que inspeciona automaticamente superfícies de **ímãs cerâmicos** e classifica cada imagem
como **superfície normal** ou **superfície com defeito**. Ele cobre cinco tipos de defeito da base
Magnetic Tile Defect: **porosidade (blowhole)**, **trinca (crack)**, **quebra de borda (break)**,
**desgaste (fray)** e **irregularidade (uneven)**.

O sistema segue as etapas clássicas de processamento de imagens: pré-processamento, detecção de
bordas, análise em frequência, segmentação, extração de características, classificação e avaliação.
Todas foram implementadas **do zero em numpy** e conferidas contra o OpenCV.

**Objetivos:** (i) localizar regiões candidatas a defeito; (ii) descrever cada região e a imagem
inteira com características geométricas, de intensidade, de textura, de bordas e de frequência;
(iii) classificar as regiões e a imagem; (iv) medir o desempenho de forma honesta, sem vazamento
entre treino e teste.

## 2. Fundamentação teórica

**Filtragem espacial.** A convolução \(g = f * h\) com um kernel gaussiano
\(G(x,y) \propto e^{-(x^2+y^2)/2\sigma^2}\) suaviza o ruído. Como o kernel é separável, ela é feita
com duas convoluções 1D. O filtro da mediana substitui cada pixel pela mediana da vizinhança; é
eficaz contra ruído impulsivo e preserva bordas. A **equalização de histograma** aplica
\(T(r_k) = (L-1)\,\mathrm{CDF}(r_k)\), e a **normalização por percentis** leva o intervalo
\([p_1, p_{99}]\) para \([0,1]\).

**Bordas.** O gradiente é estimado pelos operadores de Sobel/Prewitt/Roberts, com
\(|\nabla f| = \sqrt{g_x^2+g_y^2}\) e \(\theta = \operatorname{atan2}(g_y, g_x)\). O Laplaciano
\(\nabla^2 f\) responde a variações de 2ª ordem (manchas e linhas). O **Canny** combina suavização,
gradiente, supressão de não-máximos na direção \(\theta\) e limiarização por histerese.

**Frequência.** A DFT \(F(u,v)=\sum_x\sum_y f(x,y)e^{-j2\pi(ux/M+vy/N)}\) foi implementada pela FFT
de Cooley-Tukey (radix-2): \(X_k = E_k + W^k O_k\), \(X_{k+N/2} = E_k - W^k O_k\). O passa-baixa
gaussiano é \(H = e^{-D^2/2D_0^2}\), e o passa-alta é \(1-H\). Um **rejeita-faixa direcional**
atenua só uma faixa do espectro: aqui, a linha horizontal que concentra a energia de listras
verticais.

**Segmentação.** O **Otsu** escolhe o limiar que maximiza a variância entre classes,
\(\sigma_B^2 = \omega_0\omega_1(\mu_0-\mu_1)^2\). O **limiar robusto** usa a mediana e o MAD
(\(\hat\sigma = 1{,}4826\cdot\mathrm{MAD}\)), que não se deixam afetar pelos próprios defeitos.
Erosão, dilatação, abertura e fechamento são operações morfológicas com elemento estruturante
quadrado. A rotulação de componentes conexos (vizinhança 8) usa duas passagens com union-find.

**Características.** As geométricas são área, perímetro, circularidade \(4\pi A/P^2\),
excentricidade e razão de aspecto (pelos autovalores da matriz de momentos centrais). As de
intensidade são média, variância, assimetria, curtose e entropia. As de textura vêm da **GLCM**
(contraste, homogeneidade, energia, entropia, correlação) e do **LBP** uniforme rotação-invariante.
As de bordas são densidade, magnitude e coerência da orientação. As de frequência são a energia
por bandas, a anisotropia e a entropia espectral. A relevância de cada característica é medida
pelo escore de Fisher \((\mu_1-\mu_0)^2/(\sigma_1^2+\sigma_0^2)\).

**Classificação e avaliação.** O k-NN atribui a classe por votação entre os k vizinhos mais
próximos, após padronização z-score. A avaliação usa validação cruzada k-fold, matriz de
confusão, acurácia, precisão, revocação, especificidade, F1, acurácia balanceada, curva ROC/AUC,
e Dice/IoU para a segmentação.

## 3. Metodologia

### 3.1 Base de dados

A **Magnetic Tile Defect Dataset** tem 1344 imagens em tons de cinza de ímãs (952 normais e 392
com defeito), cada uma com uma máscara binária do defeito. Para a avaliação foi montada uma base
**balanceada**: as 392 imagens com defeito mais 392 normais sorteadas com semente fixa. Todas as
imagens são redimensionadas para 256×256.

**Achado importante:** os arquivos `expE_num_N` mostram que a **mesma peça física foi fotografada
em até 6 exposições**, com números de captura consecutivos. Na prática a base tem poucas peças
distintas: cerca de 20 com porosidade, 11 com trinca, 16 com quebra, 8 com desgaste, 18 com
irregularidade e 150 normais. As imagens foram agrupadas por peça (números de captura a menos de
200 de distância), e toda a validação é **agrupada**: uma peça nunca aparece no treino e no teste
ao mesmo tempo.

### 3.2 Pipeline

![Etapas do pipeline](resultados/etapas_trinca.png)

1. **Pré-processamento:**
   - região de interesse (descarta as faixas escuras do fundo nas laterais);
   - normalização por percentis, para compensar as 6 exposições;
   - mediana 3×3 contra ruído impulsivo;
   - gaussiano σ = 1 antes das derivadas;
   - equalização de histograma para a GLCM.
2. **Bordas:**
   - Sobel: a magnitude do gradiente na fronteira de cada região mede a nitidez do contorno;
   - Laplaciano: resposta de 2ª ordem dentro da região;
   - Canny: densidade de bordas.
3. **Frequência:** uma única FFT 2D (com preenchimento por reflexão até potência de 2) fornece:
   - o **fundo** pelo passa-baixa gaussiano (D0 = 0,012·N), que modela a iluminação irregular;
   - a imagem **sem listras**, pelo rejeita-faixa direcional que remove a textura de listras
     verticais típica da peça normal;
   - o **resíduo** (sem listras − fundo), equivalente a um passa-alta, em que os defeitos aparecem
     como regiões mais escuras que o entorno.
4. **Segmentação:**
   - mapa de escuridão \(e = \max(-\text{resíduo}, 0)\);
   - limiar \(T = \max(\text{Otsu}, -\text{mediana} + 3\hat\sigma_{MAD}, 0{,}06)\);
   - margem de 6 px na borda da imagem;
   - fechamento 5×5 (une fragmentos de trincas) e abertura por área (descarta componentes com
     menos de 12 px);
   - rotulação: cada componente é uma **região candidata**.

   A segmentação foi ajustada para **alta sensibilidade**; a seleção fica com o classificador.
5. **Características:**
   - 19 por região: geometria; contraste absoluto, relativo ao anel vizinho e normalizado pelo
     desvio do resíduo; gradiente na borda; Laplaciano; orientação; distância à borda;
   - 49 por imagem: intensidade, GLCM, LBP, bordas, espectro e resumo da segmentação.
6. **Classificação:**
   - **Regras** (linha de base): defeito se existe uma região com área ≥ A e contraste relativo ≥ C,
     com A e C ajustados por busca em grade;
   - **k-NN de regiões**: o rótulo de treino de cada região vem da máscara real (≥ 30% de
     sobreposição = defeito; regiões de imagens normais = normal). O escore da imagem é a maior
     probabilidade entre suas regiões;
   - **k-NN da imagem**: usa as 30 características globais de maior escore de Fisher;
   - **Fusão**: média das duas probabilidades.

   O k-NN usa voto balanceado (peso 1/frequência da classe), porque só 9,7% das 9078 regiões
   candidatas são defeitos.
7. **Avaliação:**
   - validação cruzada 5-fold estratificada pelo tipo de defeito e agrupada por peça;
   - k escolhido pela AUC;
   - limiares de decisão calibrados em uma validação cruzada **interna** (4 folds, só com o treino
     de cada fold).

## 4. Experimentos

### 4.1 Validação das implementações próprias

`python main.py validar` compara cada função com o OpenCV/numpy. Os resultados:

- **coincidência exata ou erro < 1e-13:** gaussiano, mediana, equalização, Sobel, Laplaciano,
  FFT/IFFT, fftshift, Otsu, erosão, dilatação e contagem de componentes conexos;
- **Canny:** 99,9% dos pixels coincidem com o `cv2.Canny`.

### 4.2 Ablação da segmentação (`resultados/experimento_segmentacao.md`)

A tabela usa 300 imagens. A *cobertura* é a fração das imagens com defeito em que alguma região
candidata cai sobre o defeito real (≥ 30% dos pixels dentro da máscara). Cada linha acumula as
mudanças da anterior.

| Configuração | Desgaste | Irregular. | Porosidade | Quebra | Trinca | Candidatas / imagem normal |
|---|---|---|---|---|---|---|
| Inicial (mediana 5×5, abertura 3×3, T ≥ 0,10) | 0,41 | 0,21 | 0,98 | 0,62 | 0,26 | 2,6 |
| + mediana 3×3 e sem abertura 3×3 | 0,47 | 0,45 | 0,98 | 0,62 | 0,58 | 3,7 |
| + limiar menor (T ≥ 0,06; 3σ) | 0,82 | 0,68 | 0,95 | 0,72 | 0,79 | 7,9 |
| + ROI 0,8 e margem de 6 px | 0,88 | 0,47 | 0,98 | 0,72 | 0,79 | 5,5 |
| + filtro rejeita-listras (final) | 0,88 | 0,79 | 0,93 | 0,72 | 0,95 | 10,7 |

Conclusões:

- A mediana 5×5 e a abertura 3×3 apagavam as trincas finas: a cobertura das trincas passou de
  0,26 para 0,58 ao trocá-las.
- A ROI e a margem removem falsos candidatos nas laterais da foto.
- O rejeita-faixa no domínio da frequência eleva a cobertura das trincas para 0,95 e a das
  irregularidades para 0,79. Em troca, gera mais candidatos pequenos, que o classificador de
  regiões aprende a descartar.

### 4.3 Vazamento entre exposições da mesma peça (`resultados/experimento_vazamento.md`)

| k-NN da imagem | Ac. balanceada (CV comum) | AUC (comum) | Ac. balanceada (CV agrupada) | AUC (agrupada) |
|---|---|---|---|---|
| k = 1 | 0,934 | 0,934 | 0,670 | 0,670 |
| k = 3 | 0,902 | 0,948 | 0,648 | 0,694 |
| k = 5 | 0,867 | 0,935 | 0,656 | 0,715 |
| k = 15 | 0,776 | 0,868 | 0,657 | 0,710 |

Com a validação cruzada comum, o k-NN parece acertar 93% das imagens. Na verdade ele só encontra,
no treino, **a mesma peça em outra exposição**. Com a validação agrupada por peça, o desempenho
real fica em torno de 0,66–0,67. Todos os resultados abaixo usam a validação agrupada.

## 5. Resultados

### 5.1 Classificação normal × defeito (784 imagens, CV 5-fold agrupada)

| Classificador | Acurácia | Precisão | Revocação | Especificidade | F1 | Ac. balanceada | AUC |
|---|---|---|---|---|---|---|---|
| Regras (área × contraste) | 0,598 | 0,608 | 0,551 | 0,645 | 0,578 | 0,598 | – |
| k-NN regiões (k = 51) | **0,726** | **0,737** | 0,702 | **0,750** | 0,719 | **0,726** | 0,799 |
| k-NN imagem (k = 5, 30 caract.) | 0,679 | 0,691 | 0,645 | 0,712 | 0,668 | 0,679 | 0,747 |
| Fusão (média) | 0,722 | 0,713 | **0,742** | 0,702 | **0,727** | 0,722 | **0,800** |

Matrizes de confusão (VP/VN/FP/FN):

- k-NN regiões: 275 / 294 / 98 / 117;
- fusão: 291 / 275 / 117 / 101.

Figuras: `resultados/matriz_confusao_*.png` e `resultados/curva_roc.png`.

### 5.2 Taxa de acerto por tipo de defeito

Na linha "normal", a taxa é a especificidade.

| Classe | n | Regras | k-NN regiões | k-NN imagem | Fusão |
|---|---|---|---|---|---|
| normal | 392 | 0,645 | 0,750 | 0,712 | 0,702 |
| porosidade | 115 | 0,470 | 0,835 | 0,652 | 0,783 |
| trinca | 57 | 0,544 | 0,596 | 0,649 | 0,842 |
| quebra | 85 | 0,529 | 0,812 | 0,729 | 0,824 |
| desgaste | 32 | 0,688 | 0,906 | 0,812 | 0,844 |
| irregularidade | 103 | 0,621 | 0,456 | 0,515 | 0,544 |

### 5.3 Segmentação × máscara real (Dice médio nas imagens com defeito)

| Classe | Todas as candidatas | Regiões aceitas pelo k-NN |
|---|---|---|
| porosidade | 0,312 | **0,518** |
| trinca | 0,154 | 0,225 |
| quebra | 0,181 | 0,176 |
| desgaste | 0,180 | 0,151 |
| irregularidade | 0,024 | 0,013 |

### 5.4 Características mais relevantes (escore de Fisher)

- **Imagem:** escore da maior região (área × contraste), contraste máximo, gradiente na borda da
  maior região, área máxima e fração da área segmentada. As características vindas da
  segmentação dominam, à frente das de textura (LBP) e das do resíduo.
- **Região:** intensidade média, área, contraste máximo, gradiente na borda relativo e contraste
  normalizado pelo desvio do resíduo.

Figuras: `resultados/fisher_*.png` e `resultados/distribuicoes_*.png`.

### 5.5 Discussão

- **A regra simples não basta.** O limiar ótimo de contraste ficou próximo de zero, e a regra
  aprendida virou praticamente "existe uma região com mais de 165 px". Isso mostra que a textura
  normal produz manchas tão escuras quanto muitos defeitos.
- **Classificar regiões funciona melhor que classificar a imagem inteira.** O k-NN de regiões
  supera o da imagem porque defeitos pequenos (poros, trincas) se diluem nas estatísticas
  globais. Ele vai melhor nos defeitos **locais e escuros**: porosidade, quebra e desgaste, com
  83–91% de detecção.
- **A fusão aumenta a revocação.** Ela detecta mais trincas (0,84) e chega à maior AUC (0,800).
- **A irregularidade (uneven) é a classe mais difícil.** É uma variação suave de brilho em uma
  grande área, que o resíduo passa-alta remove em boa parte junto com a iluminação. A máscara
  dela cobre grandes áreas (daí o Dice ≈ 0).
- **Erros comuns:** listras escuras e marcas de usinagem em peças normais (alarmes falsos), e
  defeitos de baixo contraste em exposições muito escuras (defeitos perdidos).
  Ver `resultados/galeria_fp.png` e `galeria_fn.png`.

## 6. Conclusão

O sistema implementa, do zero, todas as etapas pedidas e as combina de forma justificada. A
análise em frequência separa a iluminação (passa-baixa) e a textura de listras (rejeita-faixa) dos
defeitos. A segmentação por Otsu/MAD com morfologia gera regiões candidatas. Características
geométricas, de contraste e de bordas permitem que um k-NN distinga regiões defeituosas de falsos
candidatos.

Com uma avaliação **sem vazamento** (validação agrupada por peça), o sistema chega a **0,72–0,73
de acurácia balanceada e AUC 0,80**. Ele detecta 78–91% das porosidades, quebras, trincas e
desgastes, com 70–75% de especificidade.

Também ficou demonstrado que a validação cruzada comum nessa base superestima muito o desempenho
(93%), porque a mesma peça aparece em várias exposições.

**Limitações e trabalhos futuros:**

- poucas peças distintas por tipo de defeito (8 a 20);
- baixo desempenho na irregularidade (uneven);
- trabalhos futuros: descritores de textura locais (LBP/GLCM por região), segmentação multiescala,
  SVM com kernel e fusão das 6 exposições de cada peça (o que imita uma inspeção real com
  múltiplas iluminações).

## Referências

- Huang, Y.; Qiu, C.; Yuan, K. *Surface defect saliency of magnetic tile.* The Visual Computer, 36, 85–96, 2020.
- Gonzalez, R. C.; Woods, R. E. *Processamento Digital de Imagens*, 3ª ed. Pearson, 2010.
- Canny, J. *A computational approach to edge detection.* IEEE TPAMI, 8(6), 679–698, 1986.
- Otsu, N. *A threshold selection method from gray-level histograms.* IEEE TSMC, 9(1), 62–66, 1979.
- Haralick, R. M.; Shanmugam, K.; Dinstein, I. *Textural features for image classification.* IEEE TSMC, 3(6), 610–621, 1973.
- Ojala, T.; Pietikäinen, M.; Mäenpää, T. *Multiresolution gray-scale and rotation invariant texture classification with local binary patterns.* IEEE TPAMI, 24(7), 971–987, 2002.
- Cooley, J. W.; Tukey, J. W. *An algorithm for the machine calculation of complex Fourier series.* Math. Comp., 19, 297–301, 1965.

---

## Apêndice: roteiro sugerido para o vídeo (≤ 10 min)

| Tempo | Conteúdo | Material |
|---|---|---|
| 0:00–1:00 | Motivação: inspeção manual × automática | — |
| 1:00–2:00 | Base de dados: classes, máscaras, as 6 exposições por peça | `data/magnetic_tile/dataset.jpg` |
| 2:00–5:30 | Funcionamento, etapa por etapa, com a justificativa de cada técnica | `resultados/etapas_trinca.png` |
| 5:30–6:30 | Experimento de ablação da segmentação | tabela 4.2 |
| 6:30–7:30 | Vazamento: CV comum × agrupada | tabela 4.3 |
| 7:30–9:00 | Resultados: tabela, ROC, taxas por classe, galerias de acertos e erros | `resultados/*.png` |
| 9:00–10:00 | Demonstração ao vivo (`python main.py demo ...`) e conclusão | terminal |
