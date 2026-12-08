"""Figuras das etapas do pipeline e dos resultados da avaliação."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cv2

CORES_TIPO = {"trinca/risco": (255, 60, 60), "poro/bolha": (60, 200, 255),
              "quebra de borda": (255, 170, 0), "mancha/desgaste": (200, 80, 255)}


def anotar(img_cinza01, regioes, mascara_gt=None):
    """Desenha as regiões (verde = descartada, colorida = defeito) sobre a imagem."""
    base = (np.clip(img_cinza01, 0, 1) * 255).astype(np.uint8)
    rgb = cv2.cvtColor(base, cv2.COLOR_GRAY2RGB)
    if mascara_gt is not None and mascara_gt.any():
        contornos, _ = cv2.findContours(mascara_gt.astype(np.uint8), cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, contornos, -1, (255, 255, 0), 1)
    for r in regioes:
        x0, y0, x1, y1 = r["bbox"]
        cor = CORES_TIPO.get(r["tipo"], (255, 0, 0)) if r["defeito"] else (0, 160, 0)
        cv2.rectangle(rgb, (x0, y0), (x1, y1), cor, 1)
    return rgb


def figura_etapas(img, r, caminho, titulo="", mascara_gt=None):
    s = r["seg"]
    filtro = r["H_rejeita_listras"] * r["H_passa_baixa"].max()
    c = filtro.shape[0] // 2
    zoom = slice(c - 64, c + 64)
    d = r.get("decisao", {})
    resultado = "DEFEITO" if r["tem_defeito"] else "NORMAL"
    if "p_fusao" in d:
        resultado += f" (P={d['p_fusao']:.2f})"
    paineis = [
        ("1. Original (cinza)", r["cinza"], "gray"),
        ("1. ROI + normalização + mediana + gauss.", r["suavizada"], "gray"),
        ("1. Equalização de histograma", r["equalizada"], "gray"),
        ("2. Sobel |G|", r["sobel_mag"], "magma"),
        ("2. Laplaciano |∇²f|", np.abs(r["laplaciano"]), "magma"),
        ("2. Canny", r["canny"], "gray"),
        ("3. Espectro log|F| (FFT, centro)", r["espectro"][zoom, zoom], "inferno"),
        ("3. Filtro rejeita-listras H (centro)", filtro[zoom, zoom], "gray"),
        ("3. Imagem sem listras", r["sem_listras"], "gray"),
        ("3. Fundo (passa-baixa gaussiano)", r["fundo"], "gray"),
        ("3. Resíduo = sem listras - fundo", r["residuo"], "coolwarm"),
        (f"4. Limiar T={s['limiar']:.3f} (Otsu/MAD)", s["binaria"], "gray"),
        ("4. Fechamento + abertura por área", s["mascara"], "gray"),
        ("4. Regiões candidatas", s["rotulos"], "nipy_spectral"),
        (f"6. Resultado: {resultado}", anotar(r["cinza"], r["regioes"], mascara_gt), None),
    ]
    fig, eixos = plt.subplots(3, 5, figsize=(17, 10.5))
    for ax, (t, im, cmap) in zip(eixos.ravel(), paineis):
        if cmap == "coolwarm":
            v = np.abs(im).max() + 1e-9
            ax.imshow(im, cmap=cmap, vmin=-v, vmax=v)
        else:
            ax.imshow(im, cmap=cmap)
        ax.set_title(t, fontsize=10)
        ax.axis("off")
    fig.suptitle(titulo, fontsize=12)
    fig.tight_layout()
    fig.savefig(caminho, dpi=110)
    plt.close(fig)


def figura_matriz_confusao(m, titulo, caminho):
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(m, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(m[i, j]), ha="center", va="center",
                    color="white" if m[i, j] > m.max() / 2 else "black", fontsize=14)
    ax.set_xticks([0, 1], ["normal", "defeito"])
    ax.set_yticks([0, 1], ["normal", "defeito"])
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title(titulo, fontsize=10)
    fig.tight_layout()
    fig.savefig(caminho, dpi=120)
    plt.close(fig)


def figura_fisher(nomes, escores, caminho, n=20):
    ordem = np.argsort(escores)[::-1][:n]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh([nomes[i] for i in ordem][::-1], escores[ordem][::-1], color="steelblue")
    ax.set_xlabel("Escore de Fisher")
    ax.set_title("Características mais discriminantes (normal x defeito)")
    fig.tight_layout()
    fig.savefig(caminho, dpi=120)
    plt.close(fig)


def figura_roc(curvas, caminho, pontos=None):
    """`pontos`: {nome: (fpr, tpr)} de classificadores com um único ponto de operação."""
    fig, ax = plt.subplots(figsize=(5, 5))
    for nome, (fpr, tpr, auc) in curvas.items():
        ax.plot(fpr, tpr, label=f"{nome} (AUC={auc:.3f})")
    for nome, (fpr, tpr) in (pontos or {}).items():
        ax.plot([fpr], [tpr], "ks", label=nome)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("Taxa de falsos positivos")
    ax.set_ylabel("Taxa de verdadeiros positivos")
    ax.set_title("Curva ROC")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(caminho, dpi=120)
    plt.close(fig)


def figura_distribuicoes(X, y, nomes, selecionadas, caminho):
    k = len(selecionadas)
    cols = 3
    linhas = int(np.ceil(k / cols))
    fig, eixos = plt.subplots(linhas, cols, figsize=(12, 3 * linhas))
    for ax, i in zip(np.ravel(eixos), selecionadas):
        lo, hi = np.percentile(X[:, i], [1, 99])
        bins = np.linspace(lo, hi + 1e-9, 30)
        ax.hist(X[y == 0, i], bins=bins, alpha=0.6, label="normal", color="tab:green")
        ax.hist(X[y == 1, i], bins=bins, alpha=0.6, label="defeito", color="tab:red")
        ax.set_title(nomes[i], fontsize=9)
    for ax in np.ravel(eixos)[k:]:
        ax.axis("off")
    np.ravel(eixos)[0].legend()
    fig.tight_layout()
    fig.savefig(caminho, dpi=110)
    plt.close(fig)


def figura_galeria(exemplos, caminho, titulo):
    """exemplos: lista de (imagem RGB anotada, legenda)."""
    n = len(exemplos)
    cols = min(n, 6)
    linhas = int(np.ceil(n / cols))
    fig, eixos = plt.subplots(linhas, cols, figsize=(2.6 * cols, 2.9 * linhas))
    for ax in np.ravel(eixos):
        ax.axis("off")
    for ax, (im, leg) in zip(np.ravel(eixos), exemplos):
        ax.imshow(im)
        ax.set_title(leg, fontsize=8)
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(caminho, dpi=110)
    plt.close(fig)
