# Vazamento entre exposições da mesma peça

Na validação comum, fotos da mesma peça (exposições diferentes) caem no treino e no teste; na agrupada, cada peça fica inteira em um único fold.

| k | Ac. balanceada (comum) | AUC (comum) | Ac. balanceada (agrupada) | AUC (agrupada) |
|---|---|---|---|---|
| 1 | 0.934 | 0.934 | 0.670 | 0.670 |
| 3 | 0.902 | 0.948 | 0.648 | 0.694 |
| 5 | 0.867 | 0.935 | 0.656 | 0.715 |
| 15 | 0.776 | 0.868 | 0.657 | 0.710 |
