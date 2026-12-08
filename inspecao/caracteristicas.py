"""Etapa 5 - Extração de características (geométricas, intensidade, textura, bordas)."""
import numpy as np

from .segmentacao import dilatacao

EPS = 1e-12


# ----------------------------------------------------------------- intensidade
def entropia_histograma(valores, bins=64, faixa=(0.0, 1.0)):
    hist, _ = np.histogram(valores, bins=bins, range=faixa)
    p = hist / max(hist.sum(), 1)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def caracteristicas_intensidade(img, prefixo="int_"):
    v = img.ravel()
    mu = v.mean()
    sd = v.std()
    z = (v - mu) / (sd + EPS)
    return {prefixo + "media": float(mu), prefixo + "variancia": float(sd ** 2),
            prefixo + "desvio": float(sd), prefixo + "assimetria": float((z ** 3).mean()),
            prefixo + "curtose": float((z ** 4).mean() - 3.0),
            prefixo + "entropia": entropia_histograma(v)}


# ----------------------------------------------------------------------- GLCM
def glcm(img_q, niveis, dy, dx):
    """Matriz de coocorrência simétrica e normalizada para o deslocamento (dy, dx)."""
    H, W = img_q.shape
    y0, y1 = max(0, -dy), H - max(0, dy)
    x0, x1 = max(0, -dx), W - max(0, dx)
    a = img_q[y0:y1, x0:x1].ravel()
    b = img_q[y0 + dy:y1 + dy, x0 + dx:x1 + dx].ravel()
    m = np.bincount(a * niveis + b, minlength=niveis * niveis).reshape(niveis, niveis)
    m = m + m.T
    return m / max(m.sum(), 1)


def caracteristicas_glcm(img, niveis=16, distancia=1):
    """Contraste, homogeneidade, energia, entropia e correlação (média em 0/45/90/135 graus)."""
    q = np.clip((img * niveis).astype(np.int64), 0, niveis - 1)
    d = distancia
    i, j = np.meshgrid(np.arange(niveis), np.arange(niveis), indexing="ij")
    acum = {"glcm_contraste": 0.0, "glcm_homogeneidade": 0.0, "glcm_energia": 0.0,
            "glcm_entropia": 0.0, "glcm_correlacao": 0.0}
    deslocamentos = [(0, d), (-d, d), (-d, 0), (-d, -d)]
    for dy, dx in deslocamentos:
        P = glcm(q, niveis, dy, dx)
        mu_i = (i * P).sum()
        mu_j = (j * P).sum()
        sd_i = np.sqrt(((i - mu_i) ** 2 * P).sum())
        sd_j = np.sqrt(((j - mu_j) ** 2 * P).sum())
        nz = P[P > 0]
        acum["glcm_contraste"] += ((i - j) ** 2 * P).sum()
        acum["glcm_homogeneidade"] += (P / (1.0 + np.abs(i - j))).sum()
        acum["glcm_energia"] += np.sqrt((P ** 2).sum())
        acum["glcm_entropia"] += -(nz * np.log2(nz)).sum()
        acum["glcm_correlacao"] += ((i - mu_i) * (j - mu_j) * P).sum() / (sd_i * sd_j + EPS)
    return {k: float(v / len(deslocamentos)) for k, v in acum.items()}


# ------------------------------------------------------------------------ LBP
def _tabela_lbp_riu2():
    """Mapeia os 256 códigos LBP(8,1) para 10 classes rotação-invariantes uniformes."""
    tabela = np.zeros(256, dtype=np.int64)
    for c in range(256):
        bits = [(c >> k) & 1 for k in range(8)]
        transicoes = sum(bits[k] != bits[(k + 1) % 8] for k in range(8))
        tabela[c] = sum(bits) if transicoes <= 2 else 9
    return tabela


_TABELA_RIU2 = _tabela_lbp_riu2()


def lbp(img):
    """LBP com 8 vizinhos e raio 1, mapeado para padrões uniformes (riu2)."""
    p = np.pad(img, 1, mode="reflect")
    H, W = img.shape
    centro = p[1:H + 1, 1:W + 1]
    vizinhos = [(0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1)]
    codigo = np.zeros((H, W), dtype=np.int64)
    for k, (dy, dx) in enumerate(vizinhos):
        codigo |= (p[1 + dy:H + 1 + dy, 1 + dx:W + 1 + dx] >= centro).astype(np.int64) << k
    return _TABELA_RIU2[codigo]


def caracteristicas_lbp(img):
    h = np.bincount(lbp(img).ravel(), minlength=10).astype(np.float64)
    h /= h.sum()
    nz = h[h > 0]
    feats = {"lbp_entropia": float(-(nz * np.log2(nz)).sum()),
             "lbp_energia": float((h ** 2).sum()),
             "lbp_nao_uniforme": float(h[9])}
    for k in range(9):
        feats[f"lbp_h{k}"] = float(h[k])
    return feats


# --------------------------------------------------------------------- bordas
def caracteristicas_bordas(mapa_bordas, magnitude, orientacao):
    """Densidade de bordas, magnitude do gradiente e coerência da orientação.

    A coerência |E[exp(2i*theta)]| (ponderada pela magnitude) é ~1 quando as
    bordas têm uma orientação dominante (listras da textura) e cai quando
    surgem bordas em todas as direções (contornos de poros/trincas).
    """
    w = magnitude
    z = (w * np.exp(2j * orientacao)).sum() / (w.sum() + EPS)
    return {"borda_densidade": float(mapa_bordas.mean()),
            "borda_mag_media": float(magnitude.mean()),
            "borda_mag_desvio": float(magnitude.std()),
            "borda_mag_p99": float(np.percentile(magnitude, 99)),
            "borda_coerencia": float(np.abs(z))}


# ----------------------------------------------------------------- geometria
def propriedades_regioes(rotulos, n, escuridao, intensidade, magnitude, mapa_bordas,
                         laplaciano=None, sigma_residuo=1.0):
    """Características geométricas, de intensidade e de bordas de cada região segmentada.

    As medidas "_rel"/"_z" são normalizadas pela própria imagem (desvio robusto
    do resíduo, gradiente e Laplaciano típicos), o que as torna comparáveis
    entre fotos com exposições diferentes.
    """
    regioes = []
    if n == 0:
        return regioes
    H, W = rotulos.shape
    grad_ref = np.median(magnitude) + EPS
    if laplaciano is None:
        laplaciano = np.zeros_like(intensidade)
    lap_ref = np.median(np.abs(laplaciano)) + EPS
    ys, xs = np.nonzero(rotulos)
    ls = rotulos[ys, xs]
    ordem = np.argsort(ls, kind="stable")
    ys, xs, ls = ys[ordem], xs[ordem], ls[ordem]
    inicios = np.searchsorted(ls, np.arange(1, n + 2))
    for r in range(n):
        a, b = inicios[r], inicios[r + 1]
        yy, xx = ys[a:b], xs[a:b]
        area = yy.size
        y0, y1, x0, x1 = yy.min(), yy.max(), xx.min(), xx.max()
        sub = rotulos[y0:y1 + 1, x0:x1 + 1] == r + 1
        p = np.pad(sub, 1)
        # perímetro: arestas entre região e fundo (vizinhança-4) * pi/4
        arestas = (np.count_nonzero(p[1:, :] != p[:-1, :])
                   + np.count_nonzero(p[:, 1:] != p[:, :-1]))
        perimetro = arestas * np.pi / 4.0
        circularidade = min(4.0 * np.pi * area / (perimetro ** 2 + EPS), 1.0)
        # momentos centrais de 2ª ordem -> eixos da elipse equivalente
        cy, cx = yy.mean(), xx.mean()
        mu20 = ((xx - cx) ** 2).mean() + 1.0 / 12
        mu02 = ((yy - cy) ** 2).mean() + 1.0 / 12
        mu11 = ((xx - cx) * (yy - cy)).mean()
        delta = np.sqrt(((mu20 - mu02) / 2) ** 2 + mu11 ** 2)
        l1 = (mu20 + mu02) / 2 + delta
        l2 = max((mu20 + mu02) / 2 - delta, EPS)
        eixo_maior, eixo_menor = 4 * np.sqrt(l1), 4 * np.sqrt(l2)
        excentricidade = np.sqrt(max(1.0 - l2 / l1, 0.0))
        interior = (p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])
        borda = sub & ~interior
        by, bx = np.nonzero(borda)
        mag_borda = magnitude[by + y0, bx + x0].mean() if by.size else 0.0
        esc = escuridao[yy, xx]
        # anel de vizinhança (fundo local ao redor da região)
        m = 4
        ya, yb, xa, xb = max(0, y0 - m), min(H, y1 + m + 1), max(0, x0 - m), min(W, x1 + m + 1)
        rec = rotulos[ya:yb, xa:xb]
        anel = dilatacao(rec == r + 1, 2 * m + 1) & (rec == 0)
        viz = intensidade[ya:yb, xa:xb][anel] if anel.any() else intensidade[yy, xx]
        int_media = intensidade[yy, xx].mean()
        regioes.append({
            "rotulo": r + 1, "area": int(area), "perimetro": float(perimetro),
            "circularidade": float(circularidade), "excentricidade": float(excentricidade),
            "razao_aspecto": float(eixo_maior / (eixo_menor + EPS)),
            "eixo_maior": float(eixo_maior), "eixo_menor": float(eixo_menor),
            "solidez_bbox": float(area / ((y1 - y0 + 1) * (x1 - x0 + 1))),
            "centroide": (float(cy), float(cx)), "bbox": (int(x0), int(y0), int(x1), int(y1)),
            "contraste": float(esc.mean()), "contraste_max": float(esc.max()),
            "intensidade_media": float(int_media),
            "intensidade_desvio": float(intensidade[yy, xx].std()),
            "anel_desvio": float(viz.std()),
            "contraste_rel": float((viz.mean() - int_media) / (viz.std() + 0.01)),
            "contraste_z": float(esc.mean() / (sigma_residuo + EPS)),
            "orientacao_vertical": float(abs(np.sin(0.5 * np.arctan2(2 * mu11, mu20 - mu02)))),
            "laplaciano_rel": float(laplaciano[yy, xx].mean() / lap_ref),
            "grad_borda_rel": float(mag_borda / grad_ref),
            "mag_gradiente_borda": float(mag_borda),
            "densidade_bordas": float(mapa_bordas[yy, xx].mean()),
            "dist_borda": float(min(y0, x0, H - 1 - y1, W - 1 - x1) / min(H, W)),
        })
    return regioes


NOMES_REGIAO = ["log_area", "perimetro_norm", "circularidade", "excentricidade",
                "log_razao_aspecto", "solidez_bbox", "contraste", "contraste_max",
                "contraste_rel", "intensidade_media", "intensidade_desvio", "anel_desvio",
                "mag_gradiente_borda", "densidade_bordas", "dist_borda",
                "contraste_z", "orientacao_vertical", "laplaciano_rel", "grad_borda_rel"]


def vetor_regiao(reg):
    """Vetor de características de uma região, na ordem de NOMES_REGIAO."""
    return [np.log(reg["area"]), reg["perimetro"] / np.sqrt(reg["area"]), reg["circularidade"],
            reg["excentricidade"], np.log(reg["razao_aspecto"]), reg["solidez_bbox"],
            reg["contraste"], reg["contraste_max"], reg["contraste_rel"],
            reg["intensidade_media"], reg["intensidade_desvio"], reg["anel_desvio"],
            reg["mag_gradiente_borda"], reg["densidade_bordas"], reg["dist_borda"],
            reg["contraste_z"], reg["orientacao_vertical"], reg["laplaciano_rel"],
            reg["grad_borda_rel"]]


def tipo_defeito(regiao):
    """Sugestão do tipo de defeito pela forma (regra geométrica simples)."""
    if regiao["razao_aspecto"] >= 3.5 and regiao["circularidade"] < 0.45:
        return "trinca/risco"
    if regiao["area"] <= 150 and regiao["circularidade"] >= 0.5:
        return "poro/bolha"
    if regiao["dist_borda"] < 0.06:
        return "quebra de borda"
    return "mancha/desgaste"


def caracteristicas_segmentacao(regioes, n_pixels):
    """Resumo das regiões candidatas para compor o vetor da imagem."""
    if not regioes:
        return {"seg_n_regioes": 0.0, "seg_fracao_area": 0.0, "seg_area_max": 0.0,
                "seg_contraste_max": 0.0, "seg_escore_max": 0.0, "seg_circ_maior": 1.0,
                "seg_aspecto_maior": 1.0, "seg_grad_borda_maior": 0.0}
    escores = [r["area"] * r["contraste"] for r in regioes]
    principal = regioes[int(np.argmax(escores))]
    return {"seg_n_regioes": float(len(regioes)),
            "seg_fracao_area": float(sum(r["area"] for r in regioes) / n_pixels),
            "seg_area_max": float(max(r["area"] for r in regioes)),
            "seg_contraste_max": float(max(r["contraste"] for r in regioes)),
            "seg_escore_max": float(max(escores)),
            "seg_circ_maior": principal["circularidade"],
            "seg_aspecto_maior": principal["razao_aspecto"],
            "seg_grad_borda_maior": principal["mag_gradiente_borda"]}
