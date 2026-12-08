"""Etapa 4 - Segmentação: Otsu, limiar robusto (MAD), morfologia e rotulação."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def limiar_otsu(valores, bins=256, faixa=None):
    """Limiar que maximiza a variância entre classes: sigma_B^2 = w0 w1 (mu0 - mu1)^2."""
    v = np.asarray(valores, dtype=np.float64).ravel()
    lo, hi = faixa if faixa is not None else (v.min(), v.max())
    if hi <= lo:
        return lo
    hist, bordas = np.histogram(v, bins=bins, range=(lo, hi))
    centros = (bordas[:-1] + bordas[1:]) / 2
    p = hist / hist.sum()
    w0 = np.cumsum(p)
    w1 = 1.0 - w0
    mu = np.cumsum(p * centros)
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu_t * w0 - mu) ** 2 / (w0 * w1)
    sigma_b = np.nan_to_num(sigma_b)
    return float(centros[np.argmax(sigma_b)])


def _janelas_binarias(b, k):
    r = k // 2
    return sliding_window_view(np.pad(b, r, mode="constant", constant_values=False), (k, k))


def erosao(b, k=3):
    r = k // 2
    p = np.pad(b, r, mode="constant", constant_values=True)
    return sliding_window_view(p, (k, k)).all(axis=(-2, -1))


def dilatacao(b, k=3):
    return _janelas_binarias(b, k).any(axis=(-2, -1))


def abertura(b, k=3):
    """Erosão seguida de dilatação: remove ruídos menores que o elemento estruturante."""
    return dilatacao(erosao(b, k), k)


def fechamento(b, k=3):
    """Dilatação seguida de erosão: une fragmentos próximos (ex.: trincas interrompidas)."""
    return erosao(dilatacao(b, k), k)


def rotular_componentes(mascara):
    """Rotulação de componentes conexos (vizinhança-8) em duas passagens com union-find."""
    H, W = mascara.shape
    rotulos = np.zeros((H, W), dtype=np.int32)
    pai = [0]

    def raiz(x):
        while pai[x] != x:
            pai[x] = pai[pai[x]]
            x = pai[x]
        return x

    ys, xs = np.nonzero(mascara)
    rot = rotulos
    for y, x in zip(ys.tolist(), xs.tolist()):
        vizinhos = []
        if y > 0:
            for xx in (x - 1, x, x + 1):
                if 0 <= xx < W:
                    l = rot[y - 1, xx]
                    if l:
                        vizinhos.append(l)
        if x > 0:
            l = rot[y, x - 1]
            if l:
                vizinhos.append(l)
        if not vizinhos:
            pai.append(len(pai))
            rot[y, x] = len(pai) - 1
        else:
            m = min(raiz(v) for v in vizinhos)
            rot[y, x] = m
            for v in vizinhos:
                rv = raiz(v)
                if rv != m:
                    pai[rv] = m
    if len(pai) == 1:
        return rotulos, 0
    raizes = np.array([raiz(i) for i in range(len(pai))])
    unicas = np.unique(raizes[1:])
    mapa = np.zeros(len(pai), dtype=np.int32)
    novo = np.zeros(raizes.max() + 1, dtype=np.int32)
    novo[unicas] = np.arange(1, len(unicas) + 1)
    mapa[1:] = novo[raizes[1:]]
    return mapa[rotulos], len(unicas)


def remover_pequenos(rotulos, n, area_min):
    areas = np.bincount(rotulos.ravel(), minlength=n + 1)
    manter = areas >= area_min
    manter[0] = False
    mapa = np.zeros(n + 1, dtype=np.int32)
    mapa[manter] = np.arange(1, manter.sum() + 1)
    return mapa[rotulos], int(manter.sum())


def segmentar_defeitos(residuo, roi=None, k_desvio=4.0, limiar_min=0.10, k_abertura=3,
                       k_fechamento=5, area_min=12, margem=2, usar_otsu=True):
    """Segmenta regiões escuras (candidatas a defeito) no resíduo passa-alta.

    Mapa de escuridão e = max(-residuo, 0). Limiar
    T = max(Otsu(e), -mediana(res) + k * 1.4826 * MAD(res), limiar_min):
    o Otsu separa as duas populações quando há defeito; o termo robusto
    (desvio estimado pelo MAD do resíduo da textura) e o mínimo absoluto
    evitam que a textura normal seja segmentada quando não há defeito.
    """
    roi = np.ones(residuo.shape, bool) if roi is None else roi
    escuridao = np.clip(-residuo, 0.0, None)
    valores = residuo[roi]
    otsu = limiar_otsu(escuridao[roi])
    med = np.median(valores)
    mad = np.median(np.abs(valores - med))
    robusto = -med + k_desvio * 1.4826 * mad
    t = max(otsu if usar_otsu else 0.0, robusto, limiar_min)
    binaria = (escuridao > t) & roi
    if margem:
        binaria[:margem, :] = binaria[-margem:, :] = False
        binaria[:, :margem] = binaria[:, -margem:] = False
    aberta = abertura(binaria, k_abertura)
    fechada = fechamento(aberta, k_fechamento)
    rot, n = rotular_componentes(fechada)
    rot, n = remover_pequenos(rot, n, area_min)
    return {"limiar": t, "limiar_otsu": otsu, "limiar_robusto": robusto,
            "sigma_residuo": 1.4826 * mad,
            "binaria": binaria, "aberta": aberta, "fechada": fechada,
            "rotulos": rot, "n_regioes": n, "mascara": rot > 0}
