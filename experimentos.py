"""Experimentos complementares para o relatório.

    python experimentos.py segmentacao   # ablação das escolhas da segmentação
    python experimentos.py vazamento     # validação cruzada comum x agrupada por peça
    python experimentos.py todos

O experimento de vazamento usa resultados/caracteristicas.pkl
(gerado por "python main.py avaliar").
"""
import argparse
import os
import pickle
import time
from multiprocessing import Pool

import numpy as np

from inspecao import dados
from inspecao.pipeline import Configuracao, processar
from inspecao.avaliacao import kfold_estratificado, metricas, curva_roc
from inspecao.classificacao import KNN

RAIZ = os.path.dirname(os.path.abspath(__file__))
SAIDA = os.path.join(RAIZ, "resultados")

# Cada passo acumula as mudanças do anterior; o último é a configuração final.
PASSOS = [
    ("Inicial (mediana 5x5, abertura 3x3, T>=0,10)",
     dict(k_mediana=5, k_abertura=3, limiar_min=0.10, k_desvio=4.0, margem=2,
          roi_razao=0.6, largura_listras=0.0)),
    ("+ mediana 3x3 e sem abertura 3x3",
     dict(k_mediana=3, k_abertura=1, limiar_min=0.10, k_desvio=4.0, margem=2,
          roi_razao=0.6, largura_listras=0.0)),
    ("+ limiar menor (T>=0,06; 3 desvios)",
     dict(k_mediana=3, k_abertura=1, limiar_min=0.06, k_desvio=3.0, margem=2,
          roi_razao=0.6, largura_listras=0.0)),
    ("+ ROI 0,8 e margem de 6 px",
     dict(k_mediana=3, k_abertura=1, limiar_min=0.06, k_desvio=3.0, margem=6,
          roi_razao=0.8, largura_listras=0.0)),
    ("+ filtro rejeita-listras (final)", {}),
]


def _cobertura(args):
    item, cfg = args
    img, gt = dados.carregar_amostra(item, cfg.tamanho)
    r = processar(img, cfg)
    rot = r["seg"]["rotulos"]
    if item["rotulo"] == 0:
        return len(r["regioes"])
    if gt is None or not gt.any():
        return None
    return any(gt[rot == reg["rotulo"]].mean() >= 0.3 for reg in r["regioes"])


def experimento_segmentacao(n, processos, semente=0):
    itens = dados.listar_magnetic_tile(os.path.join(RAIZ, "data", "magnetic_tile"))
    rng = np.random.default_rng(semente)
    sel = [itens[i] for i in sorted(rng.choice(len(itens), min(n, len(itens)), replace=False))]
    classes = sorted({i["classe"] for i in sel})
    defeitos = [c for c in classes if c != "normal"]
    linhas = []
    print(f"Ablação da segmentação em {len(sel)} imagens")
    print("Cobertura = fração das imagens com defeito em que alguma região candidata")
    print("tem >= 30% dos pixels dentro da máscara real.\n")
    with Pool(processos) as pool:
        for nome, mudancas in PASSOS:
            cfg = Configuracao(**mudancas)
            t0 = time.time()
            res = pool.map(_cobertura, [(i, cfg) for i in sel], chunksize=4)
            por = {}
            for item, v in zip(sel, res):
                if v is not None:
                    por.setdefault(item["classe"], []).append(v)
            linha = [nome] + [f"{np.mean(por[c]):.2f}" for c in defeitos] + \
                    [f"{np.mean(por['normal']):.1f}"]
            linhas.append(linha)
            print(f"  {nome:<46s} " + "  ".join(linha[1:]) + f"   ({time.time() - t0:.0f} s)")
    cab = ["Configuração"] + [f"Cobertura {c}" for c in defeitos] + ["Candidatas por imagem normal"]
    md = ["| " + " | ".join(cab) + " |", "|" + "---|" * len(cab)]
    md += ["| " + " | ".join(l) + " |" for l in linhas]
    _salvar("experimento_segmentacao.md", "Ablação da segmentação", md,
            f"{len(sel)} imagens sorteadas (semente {semente}) da base balanceada.")


def experimento_vazamento(semente=42):
    caminho = os.path.join(SAIDA, "caracteristicas.pkl")
    if not os.path.exists(caminho):
        raise SystemExit("Rode antes: python main.py avaliar")
    with open(caminho, "rb") as f:
        cache = pickle.load(f)
    X, y, nomes = cache["X"], cache["y"], cache["nomes"]
    estratos = np.array(cache["classes"])
    grupos = [it["grupo"] for it in cache["itens"]]
    print("k-NN da imagem (todas as características): validação cruzada comum x agrupada\n")
    md = ["| k | Ac. balanceada (comum) | AUC (comum) | Ac. balanceada (agrupada) | AUC (agrupada) |",
          "|---|---|---|---|---|"]
    for k in (1, 3, 5, 15):
        res = []
        for g in (None, grupos):
            prob = np.zeros(len(y))
            for tr, te in kfold_estratificado(estratos, 5, semente, g):
                prob[te] = KNN(k, None, balanceado=k > 1).ajustar(X[tr], y[tr], nomes).probabilidade(X[te])
            res += [metricas(y, (prob >= 0.5).astype(int))["acuracia_balanceada"], curva_roc(y, prob)[2]]
        print(f"  k={k:2d}  comum: Ac.Bal={res[0]:.3f} AUC={res[1]:.3f}   "
              f"agrupada: Ac.Bal={res[2]:.3f} AUC={res[3]:.3f}")
        md.append(f"| {k} | {res[0]:.3f} | {res[1]:.3f} | {res[2]:.3f} | {res[3]:.3f} |")
    _salvar("experimento_vazamento.md", "Vazamento entre exposições da mesma peça", md,
            "Na validação comum, fotos da mesma peça (exposições diferentes) caem no treino "
            "e no teste; na agrupada, cada peça fica inteira em um único fold.")


def _salvar(arquivo, titulo, linhas_md, nota):
    os.makedirs(SAIDA, exist_ok=True)
    with open(os.path.join(SAIDA, arquivo), "w", encoding="utf-8") as f:
        f.write(f"# {titulo}\n\n{nota}\n\n" + "\n".join(linhas_md) + "\n")
    print(f"\nTabela salva em {os.path.join(SAIDA, arquivo)}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experimento", choices=["segmentacao", "vazamento", "todos"])
    ap.add_argument("--n", type=int, default=300, help="nº de imagens na ablação da segmentação")
    ap.add_argument("--processos", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    if args.experimento in ("segmentacao", "todos"):
        experimento_segmentacao(args.n, args.processos)
    if args.experimento in ("vazamento", "todos"):
        experimento_vazamento()


if __name__ == "__main__":
    main()
