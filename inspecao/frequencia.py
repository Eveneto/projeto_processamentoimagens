"""Etapa 3 - Análise no domínio da frequência.

FFT 2D implementada do zero (Cooley-Tukey radix-2, vetorizada nas linhas),
filtros passa-baixa/passa-alta gaussianos e características espectrais.
"""
import numpy as np


def _proxima_potencia_2(n):
    return 1 << int(np.ceil(np.log2(max(n, 1))))


def fft_linhas(x):
    """FFT 1D de cada linha de `x` (comprimento potência de 2), por decimação no tempo.

    X[k] = E[k] + W^k O[k],  X[k + N/2] = E[k] - W^k O[k],  W = exp(-2*pi*i/N)
    """
    N = x.shape[-1]
    if N == 1:
        return x.astype(np.complex128)
    if N & (N - 1):
        raise ValueError("O comprimento da FFT deve ser potência de 2")
    par = fft_linhas(x[..., 0::2])
    impar = fft_linhas(x[..., 1::2])
    w = np.exp(-2j * np.pi * np.arange(N // 2) / N)
    t = w * impar
    return np.concatenate([par + t, par - t], axis=-1)


def fft2(img):
    """DFT 2D separável: FFT nas linhas e depois nas colunas."""
    return fft_linhas(fft_linhas(np.asarray(img, dtype=np.complex128)).T).T


def ifft2(espectro):
    """Inversa via conjugação: x = conj(FFT(conj(X))) / (M N)."""
    M, N = espectro.shape
    return np.conj(fft2(np.conj(espectro))) / (M * N)


def fftshift(a):
    """Move a componente DC (0,0) para o centro do espectro."""
    M, N = a.shape
    return np.roll(np.roll(a, M // 2, axis=0), N // 2, axis=1)


def ifftshift(a):
    M, N = a.shape
    return np.roll(np.roll(a, -(M // 2), axis=0), -(N // 2), axis=1)


def distancias_centro(shape):
    M, N = shape
    u = np.arange(M) - M // 2
    v = np.arange(N) - N // 2
    V, U = np.meshgrid(v, u)
    return np.sqrt(U ** 2 + V ** 2)


def passa_baixa_gaussiano(shape, d0):
    """H(u,v) = exp(-D^2 / (2 D0^2))."""
    D = distancias_centro(shape)
    return np.exp(-(D ** 2) / (2.0 * d0 ** 2))


def rejeita_listras_verticais(shape, largura, d_min):
    """Filtro rejeita-faixa direcional.

    Listras verticais (intensidade variando só ao longo de x) concentram
    energia no eixo horizontal do espectro centrado (u ~ 0). O filtro atenua
    uma faixa gaussiana de meia-largura `largura` em torno de u = 0, preservando
    as baixas frequências (|v| < d_min) que formam o fundo/iluminação:
    H = 1 - exp(-u^2 / 2w^2) * (1 - exp(-v^2 / 2 d_min^2))
    """
    M, N = shape
    u = (np.arange(M) - M // 2)[:, None]
    v = (np.arange(N) - N // 2)[None, :]
    faixa = np.exp(-(u ** 2) / (2.0 * largura ** 2))
    altas = 1.0 - np.exp(-(v ** 2) / (2.0 * d_min ** 2))
    return 1.0 - faixa * altas


def preencher_potencia_2(img):
    """Preenchimento por reflexão até potência de 2 (reduz artefatos de borda da DFT)."""
    H, W = img.shape
    M, N = _proxima_potencia_2(H), _proxima_potencia_2(W)
    if M == H:
        M *= 2
    if N == W:
        N *= 2
    top, left = (M - H) // 2, (N - W) // 2
    p = np.pad(img, ((top, M - H - top), (left, N - W - left)), mode="reflect")
    return p, (top, left)


def separar_fundo_e_detalhes(img, d0_frac=0.012, largura_listras=0.0):
    """Uma única FFT para obter:
    - fundo (passa-baixa gaussiano): iluminação e variações lentas;
    - imagem sem listras (rejeita-faixa direcional), se largura_listras > 0.
    O resíduo (imagem sem listras - fundo) equivale a um passa-alta.
    """
    p, (top, left) = preencher_potencia_2(img)
    F = fftshift(fft2(p))
    N = max(p.shape)
    H_pb = passa_baixa_gaussiano(p.shape, d0_frac * N)
    h, w = img.shape
    recorte = (slice(top, top + h), slice(left, left + w))
    fundo = np.real(ifft2(ifftshift(F * H_pb)))[recorte]
    if largura_listras > 0:
        H_rl = rejeita_listras_verticais(p.shape, largura_listras * N, d0_frac * N)
        detalhes = np.real(ifft2(ifftshift(F * H_rl)))[recorte]
    else:
        H_rl = np.ones(p.shape)
        detalhes = img
    return {"fundo": fundo, "sem_listras": detalhes, "espectro": np.log1p(np.abs(F)),
            "H_passa_baixa": H_pb, "H_rejeita_listras": H_rl}


def janela_hann(shape):
    M, N = shape
    wy = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(M) / max(M - 1, 1))
    wx = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / max(N - 1, 1))
    return np.outer(wy, wx)


def caracteristicas_espectrais(img):
    """Distribuição de energia do espectro de potência em bandas radiais.

    - energia baixa/média/alta: fração da energia (sem DC) em r < 0.1,
      0.1 <= r < 0.3 e r >= 0.3 (r = frequência normalizada pela Nyquist);
    - anisotropia: energia concentrada no eixo horizontal do espectro
      (listras verticais da textura normal) em relação ao eixo vertical;
    - entropia espectral: espalhamento da energia entre as frequências.
    """
    x = img - img.mean()
    x = x * janela_hann(x.shape)
    H, W = x.shape
    p = np.zeros((_proxima_potencia_2(H), _proxima_potencia_2(W)))
    p[:H, :W] = x
    P = np.abs(fftshift(fft2(p))) ** 2
    M, N = P.shape
    D = distancias_centro(P.shape)
    r = D / (min(M, N) / 2.0)
    P[M // 2, N // 2] = 0.0
    total = P.sum() + 1e-12
    baixa = P[r < 0.1].sum() / total
    media = P[(r >= 0.1) & (r < 0.3)].sum() / total
    alta = P[r >= 0.3].sum() / total
    faixa = 2
    eixo_h = P[M // 2 - faixa:M // 2 + faixa + 1, :].sum()
    eixo_v = P[:, N // 2 - faixa:N // 2 + faixa + 1].sum()
    anisotropia = (eixo_h - eixo_v) / (eixo_h + eixo_v + 1e-12)
    pn = P / total
    pn = pn[pn > 0]
    entropia = float(-(pn * np.log2(pn)).sum())
    return {"esp_energia_baixa": float(baixa), "esp_energia_media": float(media),
            "esp_energia_alta": float(alta), "esp_anisotropia": float(anisotropia),
            "esp_entropia": entropia}
