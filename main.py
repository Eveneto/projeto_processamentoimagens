"""Sistema de inspeção automática de superfícies - interface de linha de comando.

Exemplos:
    python main.py validar
    python main.py avaliar
    python main.py demo --imagem data/magnetic_tile/MT_Crack/Imgs/exp1_num_249594.jpg
"""
import argparse
import json
import os
import pickle
import time
from multiprocessing import Pool

import numpy as np

from inspecao import dados
from inspecao.pipeline import Configuracao, processar
from inspecao.avaliacao import metricas, matriz_confusao, kfold_estratificado, curva_roc
from inspecao.caracteristicas import NOMES_REGIAO
from inspecao.classificacao import (KNN, ClassificadorRegras, ModeloInspecao, escore_fisher,
                                    escore_regioes)
from inspecao import visualizacao as vis

RAIZ = os.path.dirname(os.path.abspath(__file__))
BASE_PADRAO = os.path.join(RAIZ, "data", "magnetic_tile")
SAIDA_PADRAO = os.path.join(RAIZ, "resultados")
SOBREPOSICAO_POSITIVA = 0.3   # região com >= 30% dos pixels dentro da máscara real = defeito
SOBREPOSICAO_NEGATIVA = 0.05  # região com < 5% dos pixels na máscara = falso candidato


# --------------------------------------------------------------------- extrair
def _processar_item(args):
    item, cfg = args
    img, gt = dados.carregar_amostra(item, cfg.tamanho)
    r = processar(img, cfg)
    rot = r["seg"]["rotulos"]
    regioes = []
    for reg, vet in zip(r["regioes"], r["vetores_regioes"]):
        reg = {k: v for k, v in reg.items() if k != "defeito"}
        reg["vetor"] = vet
        if gt is not None:
            m = rot == reg["rotulo"]
            reg["inter_gt"] = int(gt[m].sum())
            reg["sobreposicao_gt"] = reg["inter_gt"] / reg["area"]
        regioes.append(reg)
    return {"caracteristicas": r["caracteristicas"], "regioes": regioes,
            "area_gt": int(gt.sum()) if gt is not None else None}


def listar_itens(args):
    if args.base_propria:
        return dados.listar_pasta(args.base_propria)
    return dados.listar_magnetic_tile(args.base, balanceado=not args.todas, semente=args.semente)


def extrair(args, cfg):
    itens = listar_itens(args)
    print(f"Processando {len(itens)} imagens "
          f"({sum(i['rotulo'] == 0 for i in itens)} normais, "
          f"{sum(i['rotulo'] == 1 for i in itens)} com defeito) com {args.processos} processos...")
    t0 = time.time()
    tarefas = [(i, cfg) for i in itens]
    if args.processos > 1:
        with Pool(args.processos) as pool:
            res = []
            for k, r in enumerate(pool.imap(_processar_item, tarefas, chunksize=4), 1):
                res.append(r)
                if k % 100 == 0:
                    print(f"  {k}/{len(itens)} ({time.time() - t0:.0f} s)")
    else:
        res = [_processar_item(t) for t in tarefas]
    nomes = list(res[0]["caracteristicas"].keys())
    cache = {
        "itens": itens, "nomes": nomes, "config": cfg.dicionario(),
        "X": np.array([[r["caracteristicas"][n] for n in nomes] for r in res]),
        "y": np.array([i["rotulo"] for i in itens]),
        "classes": [i["classe"] for i in itens],
        "regioes": [r["regioes"] for r in res],
        "area_gt": [r["area_gt"] for r in res],
    }
    os.makedirs(args.saida, exist_ok=True)
    with open(os.path.join(args.saida, "caracteristicas.pkl"), "wb") as f:
        pickle.dump(cache, f)
    print(f"Extração concluída em {time.time() - t0:.1f} s")
    return cache


# --------------------------------------------------------------------- avaliar
def dados_regioes(cache, indices):
    """Empilha as regiões das imagens `indices` com rótulo derivado da máscara real.

    Regiões de imagens normais = 0; em imagens com defeito, sobreposição com a
    máscara >= 30% = 1 e < 5% = 0 (casos intermediários são ignorados no treino).
    """
    X, y = [], []
    for i in indices:
        for reg in cache["regioes"][i]:
            if cache["y"][i] == 0:
                rot = 0
            elif reg.get("sobreposicao_gt") is None:
                rot = 1
            elif reg["sobreposicao_gt"] >= SOBREPOSICAO_POSITIVA:
                rot = 1
            elif reg["sobreposicao_gt"] < SOBREPOSICAO_NEGATIVA:
                rot = 0
            else:
                continue
            X.append(reg["vetor"])
            y.append(rot)
    return np.array(X).reshape(-1, len(NOMES_REGIAO)), np.array(y, dtype=np.int64)


def validacao_cruzada(cache, k_img, nc_img, k_reg, folds=5, semente=42, calibrar=True):
    """Validação cruzada estratificada pela classe de defeito e agrupada por peça:
    as imagens (e regiões) de uma peça de teste nunca aparecem no treino.

    Os limiares de decisão de cada fold são calibrados por uma validação
    cruzada interna (4 folds, também agrupada) feita só com o treino.
    """
    y, regioes = cache["y"], cache["regioes"]
    n = len(y)
    saida = {"regras": np.zeros_like(y), "prob_img": np.zeros(n), "prob_reg": [None] * n,
             "escore_reg": np.zeros(n), "limiares": [], "tau": np.zeros((n, 3))}
    estratos = np.array(cache["classes"])
    grupos = np.array([it.get("grupo", it["imagem"]) for it in cache["itens"]])
    for treino, teste in kfold_estratificado(estratos, folds, semente, grupos):
        regra = ClassificadorRegras().ajustar([regioes[i] for i in treino], y[treino])
        saida["regras"][teste] = regra.prever([regioes[i] for i in teste])
        saida["limiares"].append((regra.area_min, regra.contraste_min))
        p_img, p_reg = _pontuar(cache, treino, teste, k_img, nc_img, k_reg)
        saida["prob_img"][teste] = p_img
        for i, p in zip(teste, p_reg):
            saida["prob_reg"][i] = p
        saida["escore_reg"][teste] = escore_regioes(p_reg)
        if calibrar:
            oof_img, oof_reg = np.zeros(len(treino)), np.zeros(len(treino))
            for tr2, te2 in kfold_estratificado(estratos[treino], 4, semente + 1, grupos[treino]):
                a, b = _pontuar(cache, treino[tr2], treino[te2], k_img, nc_img, k_reg)
                oof_img[te2], oof_reg[te2] = a, escore_regioes(b)
            yt = y[treino]
            saida["tau"][teste] = [melhor_limiar(yt, oof_img), melhor_limiar(yt, oof_reg),
                                   melhor_limiar(yt, (oof_img + oof_reg) / 2)]
        else:
            saida["tau"][teste] = 0.5
    return saida


def _pontuar(cache, treino, teste, k_img, nc_img, k_reg):
    """Treina os k-NN (imagem e regiões) em `treino` e pontua as imagens de `teste`."""
    X, y = cache["X"], cache["y"]
    p_img = np.zeros(len(teste))
    p_reg = [np.zeros(0)] * len(teste)
    if k_img:
        knn = KNN(k_img, nc_img).ajustar(X[treino], y[treino], cache["nomes"])
        p_img = knn.probabilidade(X[teste])
    if k_reg:
        Xr, yr = dados_regioes(cache, treino)
        knn_r = KNN(k_reg, None).ajustar(Xr, yr, NOMES_REGIAO)
        vetores = [np.array([reg["vetor"] for reg in cache["regioes"][i]]).reshape(-1, Xr.shape[1])
                   for i in teste]
        todos = knn_r.probabilidade(np.vstack(vetores)) if sum(map(len, vetores)) else np.zeros(0)
        p_reg, ini = [], 0
        for v in vetores:
            p_reg.append(todos[ini:ini + len(v)])
            ini += len(v)
    return p_img, p_reg


def melhor_limiar(y, escore):
    """Limiar que maximiza a acurácia balanceada (pontos médios entre escores distintos)."""
    valores = np.unique(escore)
    candidatos = np.concatenate([[valores[0] - 1e-9], (valores[:-1] + valores[1:]) / 2,
                                 [valores[-1] + 1e-9]])
    melhor, tau = -1.0, 0.5
    for t in candidatos:
        pred = escore >= t
        ba = (np.mean(pred[y == 1]) + np.mean(~pred[y == 0])) / 2
        if ba > melhor:
            melhor, tau = ba, float(t)
    return tau


def taxa_por_classe(y_pred, classes):
    tabela = {}
    for c in sorted(set(classes)):
        idx = [i for i, cc in enumerate(classes) if cc == c]
        alvo = 0 if c == "normal" else 1
        tabela[c] = {"n": len(idx), "taxa_acerto": float(np.mean(y_pred[idx] == alvo))}
    return tabela


def dice_por_classe(cache, selecao):
    """Dice/IoU entre a união das regiões selecionadas e a máscara real (imagens com defeito)."""
    res = {}
    for i, c in enumerate(cache["classes"]):
        gt = cache["area_gt"][i]
        if cache["y"][i] != 1 or not gt:
            continue
        regs = [reg for reg, s in zip(cache["regioes"][i], selecao[i]) if s]
        inter = sum(reg["inter_gt"] for reg in regs)
        pred = sum(reg["area"] for reg in regs)
        res.setdefault(c, []).append((2 * inter / (pred + gt), inter / (pred + gt - inter)))
    return {c: {"dice": float(np.mean([d for d, _ in v])), "iou": float(np.mean([j for _, j in v])),
                "n": len(v)} for c, v in res.items()}


def carregar_cache(args, cfg):
    caminho = os.path.join(args.saida, "caracteristicas.pkl")
    if os.path.exists(caminho) and not args.reextrair:
        with open(caminho, "rb") as f:
            cache = pickle.load(f)
        if cache["config"] == cfg.dicionario():
            print(f"Usando características em cache: {caminho} ({len(cache['y'])} imagens)")
            return cache
        print("Configuração mudou desde a última extração; extraindo novamente.")
    return extrair(args, cfg)


def avaliar(args, cfg):
    cache = carregar_cache(args, cfg)
    X, y, nomes, classes = cache["X"], cache["y"], cache["nomes"], cache["classes"]
    os.makedirs(args.saida, exist_ok=True)
    s = args.semente

    print("\n[Busca de hiperparâmetros por validação cruzada 5-fold agrupada por peça - AUC]")
    print("k-NN da imagem (características globais):")
    grade_img = {}
    for nc in (10, 20, 30, len(nomes)):
        linha = []
        for kv in (3, 5, 9, 15, 31):
            cv = validacao_cruzada(cache, kv, nc, 0, semente=s, calibrar=False)
            grade_img[(nc, kv)] = curva_roc(y, cv["prob_img"])[2]
            linha.append(f"k={kv}: {grade_img[(nc, kv)]:.3f}")
        print(f"  {nc:3d} características | " + "  ".join(linha))
    nc_img, k_img = max(grade_img, key=grade_img.get)
    print(f"  -> escolhido: {nc_img} características, k={k_img}")

    print("k-NN das regiões (escore da imagem = maior P(defeito) entre suas regiões):")
    grade_reg = {}
    for kv in (9, 15, 31, 51, 101):
        cv = validacao_cruzada(cache, 0, 0, kv, semente=s, calibrar=False)
        grade_reg[kv] = curva_roc(y, cv["escore_reg"])[2]
    print("  " + "  ".join(f"k={kv}: {v:.3f}" for kv, v in grade_reg.items()))
    k_reg = max(grade_reg, key=grade_reg.get)
    print(f"  -> escolhido: k={k_reg}")

    cv = validacao_cruzada(cache, k_img, nc_img, k_reg, semente=s)
    p_fusao = (cv["prob_img"] + cv["escore_reg"]) / 2
    tau = cv["tau"]
    preds = {
        "Regras (área x contraste)": cv["regras"],
        "k-NN regiões": (cv["escore_reg"] >= tau[:, 1]).astype(int),
        "k-NN imagem": (cv["prob_img"] >= tau[:, 0]).astype(int),
        "Fusão (média)": (p_fusao >= tau[:, 2]).astype(int),
    }
    res_metricas = {n: metricas(y, p) for n, p in preds.items()}
    # a regra tem limiares fixos (um único ponto de operação), por isso não tem curva ROC
    curvas = {"k-NN regiões": curva_roc(y, cv["escore_reg"]),
              "k-NN imagem": curva_roc(y, cv["prob_img"]),
              "Fusão (média)": curva_roc(y, p_fusao)}
    for n, m in res_metricas.items():
        m["auc"] = curvas[n][2] if n in curvas else None

    print("\n[Resultados - validação cruzada 5-fold]")
    print(f"  {'Classificador':<26s} Acurác. Precis. Revoc. Especif.  F1    Ac.Bal.  AUC")
    for n, m in res_metricas.items():
        auc = f"{m['auc']:.3f}" if m["auc"] is not None else "  -"
        print(f"  {n:<26s} {m['acuracia']:.3f}   {m['precisao']:.3f}   {m['revocacao']:.3f}  "
              f"{m['especificidade']:.3f}    {m['f1']:.3f} {m['acuracia_balanceada']:.3f}    {auc}")

    por_classe = {n: taxa_por_classe(p, classes) for n, p in preds.items()}
    print("\nTaxa de acerto por classe (normal = especificidade; defeitos = taxa de detecção)")
    print(f"  {'classe':<26s} {'n':>4s}  " + "  ".join(f"{n[:13]:>13s}" for n in preds))
    for c in por_classe["k-NN imagem"]:
        print(f"  {c:<26s} {por_classe['k-NN imagem'][c]['n']:4d}  "
              + "  ".join(f"{por_classe[n][c]['taxa_acerto']:13.3f}" for n in preds))

    todas = [[True] * len(rs) for rs in cache["regioes"]]
    aceitas = [list(p >= t) for p, t in zip(cv["prob_reg"], tau[:, 1])]
    seg = {"candidatas": dice_por_classe(cache, todas), "aceitas_knn": dice_por_classe(cache, aceitas)}
    print("\nSegmentação x máscara real (imagens com defeito): Dice médio")
    print(f"  {'classe':<26s} todas as candidatas   regiões aceitas pelo k-NN")
    for c in seg["candidatas"]:
        print(f"  {c:<26s} {seg['candidatas'][c]['dice']:.3f}                 {seg['aceitas_knn'][c]['dice']:.3f}")

    # modelo final treinado com toda a base (usado pelo comando demo)
    regra = ClassificadorRegras().ajustar(cache["regioes"], y)
    knn_img = KNN(k_img, nc_img).ajustar(X, y, nomes)
    Xr, yr = dados_regioes(cache, range(len(y)))
    knn_reg = KNN(k_reg, None).ajustar(Xr, yr, NOMES_REGIAO)
    limiares_finais = (melhor_limiar(y, cv["prob_img"]), melhor_limiar(y, cv["escore_reg"]),
                       melhor_limiar(y, p_fusao))
    modelo = ModeloInspecao(knn_img, knn_reg, regra, nomes, *limiares_finais)
    with open(os.path.join(args.saida, "modelo.pkl"), "wb") as f:
        pickle.dump({"modelo": modelo, "config": cfg.dicionario()}, f)
    fisher_img = escore_fisher(knn_img.pad.transformar(X), y)
    fisher_reg = escore_fisher(knn_reg.pad.transformar(Xr), yr)

    for n, p in preds.items():
        arq = "matriz_confusao_" + n.split()[0].lower().replace("-", "") + \
              ("_" + n.split()[1] if n.startswith("k-NN") else "") + ".png"
        vis.figura_matriz_confusao(matriz_confusao(y, p), n, os.path.join(args.saida, arq))
    m_r = res_metricas["Regras (área x contraste)"]
    vis.figura_roc(curvas, os.path.join(args.saida, "curva_roc.png"),
                   {"Regras (ponto de operação)": (1 - m_r["especificidade"], m_r["revocacao"])})
    vis.figura_fisher(nomes, fisher_img, os.path.join(args.saida, "fisher_imagem.png"))
    vis.figura_fisher(NOMES_REGIAO, fisher_reg, os.path.join(args.saida, "fisher_regioes.png"),
                      n=len(NOMES_REGIAO))
    vis.figura_distribuicoes(X, y, nomes, list(np.argsort(fisher_img)[::-1][:9]),
                             os.path.join(args.saida, "distribuicoes_imagem.png"))
    vis.figura_distribuicoes(Xr, yr, NOMES_REGIAO, list(np.argsort(fisher_reg)[::-1][:9]),
                             os.path.join(args.saida, "distribuicoes_regioes.png"))
    gerar_galerias(cache, preds["Fusão (média)"], cv["prob_reg"], tau[:, 1], cfg, args.saida, s)

    resumo = {
        "base": args.base_propria or args.base, "n_imagens": int(len(y)),
        "n_normais": int((y == 0).sum()), "n_defeitos": int((y == 1).sum()),
        "n_regioes_treino": int(len(yr)), "n_regioes_defeito": int(yr.sum()),
        "configuracao": cfg.dicionario(),
        "hiperparametros": {"knn_imagem": {"k": int(k_img), "n_caracteristicas": int(nc_img)},
                            "knn_regioes": {"k": int(k_reg)},
                            "limiares_decisao_finais": {"imagem": limiares_finais[0],
                                                        "regioes": limiares_finais[1],
                                                        "fusao": limiares_finais[2]},
                            "regras_limiares_por_fold": cv["limiares"],
                            "regras_limiar_final": [regra.area_min, regra.contraste_min]},
        "caracteristicas_selecionadas_imagem": knn_img.nomes_selecionados,
        "metricas_cv": res_metricas,
        "por_classe": por_classe, "segmentacao_dice": seg,
        "grade_knn_imagem": {f"{nc}carac_k{kv}": v for (nc, kv), v in grade_img.items()},
        "grade_knn_regioes": {f"k{kv}": v for kv, v in grade_reg.items()},
        "fisher_imagem": dict(sorted(zip(nomes, map(float, fisher_img)), key=lambda t: -t[1])),
        "fisher_regioes": dict(sorted(zip(NOMES_REGIAO, map(float, fisher_reg)), key=lambda t: -t[1])),
    }
    with open(os.path.join(args.saida, "metricas.json"), "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)
    print(f"\nResultados, figuras e modelo salvos em {args.saida}")


def gerar_galerias(cache, pred, prob_reg, tau_reg, cfg, saida, semente):
    """Exemplos de acertos e erros com as regiões desenhadas segundo o k-NN de regiões
    (probabilidades da validação cruzada, ou seja, imagem fora do treino)."""
    y = cache["y"]
    rng = np.random.default_rng(semente)
    grupos = {"VP (defeito detectado)": (y == 1) & (pred == 1),
              "VN (normal correto)": (y == 0) & (pred == 0),
              "FP (alarme falso)": (y == 0) & (pred == 1),
              "FN (defeito não detectado)": (y == 1) & (pred == 0)}
    for nome, m in grupos.items():
        idx = np.flatnonzero(m)
        if not len(idx):
            continue
        exemplos = []
        for i in rng.choice(idx, size=min(12, len(idx)), replace=False):
            item = cache["itens"][i]
            img, gt = dados.carregar_amostra(item, cfg.tamanho)
            r = processar(img, cfg)
            for reg, p in zip(r["regioes"], prob_reg[i]):
                reg["defeito"] = bool(p >= tau_reg[i])
            exemplos.append((vis.anotar(r["cinza"], r["regioes"], gt), item["classe"]))
        arquivo = "galeria_" + nome.split()[0].lower() + ".png"
        vis.figura_galeria(exemplos, os.path.join(saida, arquivo),
                           f"{nome}\namarelo: máscara real | verde: região descartada | "
                           f"outras cores: região classificada como defeito")


# ------------------------------------------------------------------------ demo
def demo(args, cfg):
    caminho_modelo = os.path.join(args.saida, "modelo.pkl")
    modelo = None
    if os.path.exists(caminho_modelo):
        with open(caminho_modelo, "rb") as f:
            salvo = pickle.load(f)
        modelo = salvo["modelo"]
        cfg = Configuracao(**salvo["config"])
    item = {"imagem": args.imagem, "mascara": os.path.splitext(args.imagem)[0] + ".png"}
    if item["mascara"] == args.imagem:
        item["mascara"] = None
    img, gt = dados.carregar_amostra(item, cfg.tamanho)
    t0 = time.time()
    r = processar(img, cfg, modelo)
    print(f"Imagem: {args.imagem}  (processada em {time.time() - t0:.2f} s)")
    print(f"Limiar de segmentação T = {r['seg']['limiar']:.3f} "
          f"(Otsu={r['seg']['limiar_otsu']:.3f}, robusto={r['seg']['limiar_robusto']:.3f})")
    print(f"{len(r['regioes'])} regiões candidatas:")
    print("   #   área  perím.  circ.  excent.  aspecto  contr.rel  grad.borda  P(def.)  tipo sugerido     decisão")
    for reg in r["regioes"]:
        print(f"  {reg['rotulo']:2d} {reg['area']:6d} {reg['perimetro']:7.1f} {reg['circularidade']:6.2f}"
              f" {reg['excentricidade']:8.2f} {reg['razao_aspecto']:8.2f} {reg['contraste_rel']:10.2f}"
              f" {reg['mag_gradiente_borda']:11.3f}  {reg.get('prob_defeito', float('nan')):7.2f}  "
              f"{reg['tipo']:<17s} {'DEFEITO' if reg['defeito'] else 'normal'}")
    d = r["decisao"]
    if modelo is not None:
        print(f"\nP(defeito) pelo k-NN da imagem = {d['p_imagem']:.2f} | "
              f"maior P(defeito) entre as regiões = {d['p_regioes']:.2f} | fusão = {d['p_fusao']:.2f}")
    else:
        print("\n(modelo não encontrado: usando a regra padrão; rode 'python main.py avaliar')")
    print(f"DECISÃO: {'SUPERFÍCIE COM DEFEITO' if r['tem_defeito'] else 'SUPERFÍCIE NORMAL'}")
    os.makedirs(args.saida, exist_ok=True)
    nome = os.path.splitext(os.path.basename(args.imagem))[0]
    destino = args.figura or os.path.join(args.saida, f"etapas_{nome}.png")
    vis.figura_etapas(img, r, destino, os.path.basename(args.imagem), gt)
    print(f"Figura com todas as etapas salva em {destino}")


def main():
    ap = argparse.ArgumentParser(description="Inspeção automática de superfícies")
    ap.add_argument("comando", choices=["demo", "extrair", "avaliar", "validar"])
    ap.add_argument("--imagem", help="imagem para o comando demo")
    ap.add_argument("--figura", help="caminho da figura de saída do demo")
    ap.add_argument("--base", default=BASE_PADRAO, help="raiz da base Magnetic Tile")
    ap.add_argument("--base-propria", help="pasta com subpastas normal/ e defeito/")
    ap.add_argument("--todas", action="store_true",
                    help="usa todas as imagens normais (sem balancear as classes)")
    ap.add_argument("--saida", default=SAIDA_PADRAO)
    ap.add_argument("--processos", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--semente", type=int, default=42)
    ap.add_argument("--reextrair", action="store_true", help="ignora o cache de características")
    args = ap.parse_args()
    cfg = Configuracao()

    if args.comando == "demo":
        if not args.imagem:
            ap.error("informe --imagem")
        demo(args, cfg)
    elif args.comando == "extrair":
        extrair(args, cfg)
    elif args.comando == "avaliar":
        avaliar(args, cfg)
    else:
        import validar_implementacoes
        validar_implementacoes.main()


if __name__ == "__main__":
    main()
