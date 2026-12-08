"""Etapa 1 - Pré-processamento (implementações do zero com numpy)."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

EPS = 1e-12


def para_cinza(img):
    """Converte BGR (uint8) em tons de cinza float64 no intervalo [0, 1]."""
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 3:
        b, g, r = img[..., 0], img[..., 1], img[..., 2]
        img = 0.114 * b + 0.587 * g + 0.299 * r
    if img.max() > 1.0:
        img = img / 255.0
    return img


def normalizar_intensidade(img, p_baixo=1.0, p_alto=99.0):
    """Alongamento de contraste por percentis: mapeia [p_baixo, p_alto] para [0, 1].

    Usar percentis (em vez de mínimo/máximo) torna a normalização robusta a
    pixels saturados e ao ruído impulsivo.
    """
    lo, hi = np.percentile(img, [p_baixo, p_alto])
    return np.clip((img - lo) / (hi - lo + EPS), 0.0, 1.0)


def convolucao2d(img, kernel):
    """Convolução 2D com borda refletida (equivalente ao BORDER_REFLECT_101 do OpenCV).

    Implementada como soma de cópias deslocadas da imagem ponderadas pelos
    coeficientes do kernel (vetorizado, sem laços por pixel).
    """
    k = np.asarray(kernel, dtype=np.float64)[::-1, ::-1]
    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2
    H, W = img.shape
    p = np.pad(img, ((ph, ph), (pw, pw)), mode="reflect")
    out = np.zeros((H, W), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            if k[i, j] != 0.0:
                out += k[i, j] * p[i:i + H, j:j + W]
    return out


def kernel_gaussiano_1d(sigma, raio=None):
    if raio is None:
        raio = int(np.ceil(3 * sigma))
    x = np.arange(-raio, raio + 1, dtype=np.float64)
    g = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def filtro_gaussiano(img, sigma=1.0):
    """Suavização gaussiana separável: G(x,y) = G(x)G(y) -> duas convoluções 1D."""
    g = kernel_gaussiano_1d(sigma)
    tmp = convolucao2d(img, g[np.newaxis, :])
    return convolucao2d(tmp, g[:, np.newaxis])


def filtro_mediana(img, k=5):
    """Filtro da mediana k x k: remove ruído impulsivo preservando bordas."""
    r = k // 2
    p = np.pad(img, r, mode="reflect")
    janelas = sliding_window_view(p, (k, k))
    return np.median(janelas, axis=(-2, -1))


def equalizar_histograma(img, niveis=256):
    """Equalização de histograma: T(r_k) = (L-1) * CDF(r_k), retornando em [0, 1]."""
    q = np.clip(np.round(img * (niveis - 1)), 0, niveis - 1).astype(np.int64)
    hist = np.bincount(q.ravel(), minlength=niveis)
    cdf = np.cumsum(hist)
    cdf_min = cdf[cdf > 0][0]
    lut = np.round((cdf - cdf_min) / max(q.size - cdf_min, 1) * (niveis - 1))
    lut = np.clip(lut, 0, niveis - 1)
    return lut[q] / (niveis - 1)


def _limites_validos(perfil, fracao_max=0.12, razao=0.6):
    """Índices [ini, fim) do perfil sem as faixas escuras das extremidades."""
    n = perfil.size
    ref = np.median(perfil)
    lim = int(fracao_max * n)
    ini, fim = 0, n
    while ini < lim and perfil[ini] < razao * ref:
        ini += 1
    while n - fim < lim and perfil[fim - 1] < razao * ref:
        fim -= 1
    return ini, fim


def regiao_de_interesse(cinza, fracao_max=0.12, razao=0.6):
    """Detecta faixas escuras nas bordas da foto (fundo fora da peça).

    Usa os perfis de média por coluna e por linha: colunas/linhas das
    extremidades com média < razao * mediana são consideradas fundo.
    Retorna a imagem com essas faixas substituídas pela coluna/linha válida
    mais próxima (evita bordas artificiais nos filtros) e a máscara da ROI.
    """
    c0, c1 = _limites_validos(cinza.mean(axis=0), fracao_max, razao)
    r0, r1 = _limites_validos(cinza.mean(axis=1), fracao_max, razao)
    H, W = cinza.shape
    idx_y = np.clip(np.arange(H), r0, r1 - 1)
    idx_x = np.clip(np.arange(W), c0, c1 - 1)
    preenchida = cinza[np.ix_(idx_y, idx_x)]
    roi = np.zeros((H, W), dtype=bool)
    roi[r0:r1, c0:c1] = True
    return preenchida, roi


def preprocessar(img, k_mediana=5, sigma=1.0, roi_razao=0.6):
    """Sequência usada pelo sistema: cinza -> ROI -> normalização -> mediana -> gaussiano.

    Retorna também a versão equalizada (usada na análise de textura/GLCM,
    pois remove a dependência do brilho global da peça).
    """
    original = para_cinza(img)
    cinza, roi = regiao_de_interesse(original, razao=roi_razao)
    norm = normalizar_intensidade(cinza)
    med = filtro_mediana(norm, k_mediana)
    suave = filtro_gaussiano(med, sigma)
    equal = equalizar_histograma(suave)
    return {"cinza": original, "roi": roi, "normalizada": norm, "mediana": med,
            "suavizada": suave, "equalizada": equal}
