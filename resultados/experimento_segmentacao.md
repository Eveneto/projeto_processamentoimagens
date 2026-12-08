# Ablação da segmentação

300 imagens sorteadas (semente 0) da base balanceada.

| Configuração | Cobertura desgaste (fray) | Cobertura irregularidade (uneven) | Cobertura porosidade (blowhole) | Cobertura quebra (break) | Cobertura trinca (crack) | Candidatas por imagem normal |
|---|---|---|---|---|---|---|
| Inicial (mediana 5x5, abertura 3x3, T>=0,10) | 0.41 | 0.21 | 0.98 | 0.62 | 0.26 | 2.6 |
| + mediana 3x3 e sem abertura 3x3 | 0.47 | 0.45 | 0.98 | 0.62 | 0.58 | 3.7 |
| + limiar menor (T>=0,06; 3 desvios) | 0.82 | 0.68 | 0.95 | 0.72 | 0.79 | 7.9 |
| + ROI 0,8 e margem de 6 px | 0.88 | 0.47 | 0.98 | 0.72 | 0.79 | 5.5 |
| + filtro rejeita-listras (final) | 0.88 | 0.79 | 0.93 | 0.72 | 0.95 | 10.7 |
