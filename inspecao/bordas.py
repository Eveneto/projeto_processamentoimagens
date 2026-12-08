"""Etapa 2 - Detecção de bordas (Sobel, Prewitt, Roberts, Laplaciano e Canny do zero)."""
import numpy as np

from .preprocessamento import convolucao2d, filtro_gaussiano

SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = SOBEL_X.T
PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
PREWITT_Y = PREWITT_X.T
ROBERTS_X = np.array([[1, 0], [0, -1]], dtype=np.float64)
ROBERTS_Y = np.array([[0, 1], [-1, 0]], dtype=np.float64)
LAPLACIANO = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)

_OPERADORES = {
    "sobel": (SOBEL_X, SOBEL_Y),
    "prewitt": (PREWITT_X, PREWITT_Y),
    "roberts": (ROBERTS_X, ROBERTS_Y),
}


def gradiente(img, operador="sobel"):
    """Retorna (gx, gy, magnitude, orientação em radianos)."""
    kx, ky = _OPERADORES[operador]
    # convolucao2d espelha o kernel; espelhamos de volta para obter a
    # correlação usual (gx positivo quando a intensidade cresce para a direita).
    gx = convolucao2d(img, kx[::-1, ::-1])
    gy = convolucao2d(img, ky[::-1, ::-1])
    mag = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx)
    return gx, gy, mag, ang


def laplaciano(img):
    return convolucao2d(img, LAPLACIANO)


def _deslocar(a, dy, dx, valor=0.0):
    """Desloca a matriz preenchendo a borda com `valor` (out[y,x] = a[y+dy, x+dx])."""
    H, W = a.shape
    out = np.full_like(a, valor)
    ys = slice(max(0, -dy), H - max(0, dy))
    xs = slice(max(0, -dx), W - max(0, dx))
    yd = slice(max(0, dy), H - max(0, -dy))
    xd = slice(max(0, dx), W - max(0, -dx))
    out[ys, xs] = a[yd, xd]
    return out


def supressao_nao_maximos(mag, ang):
    """Mantém apenas máximos locais ao longo da direção do gradiente."""
    angulo = (np.rad2deg(ang) + 180.0) % 180.0
    direcao = np.zeros(mag.shape, dtype=np.int8)       # 0 graus
    direcao[(angulo >= 22.5) & (angulo < 67.5)] = 1     # 45 graus
    direcao[(angulo >= 67.5) & (angulo < 112.5)] = 2    # 90 graus
    direcao[(angulo >= 112.5) & (angulo < 157.5)] = 3   # 135 graus
    vizinhos = {0: ((0, 1), (0, -1)), 1: ((1, 1), (-1, -1)),
                2: ((1, 0), (-1, 0)), 3: ((1, -1), (-1, 1))}
    saida = np.zeros_like(mag)
    for d, ((dy1, dx1), (dy2, dx2)) in vizinhos.items():
        n1 = _deslocar(mag, dy1, dx1)
        n2 = _deslocar(mag, dy2, dx2)
        m = (direcao == d) & (mag >= n1) & (mag >= n2)
        saida[m] = mag[m]
    return saida


def dilatar_3x3(b):
    out = b.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                out |= _deslocar(b, dy, dx, False)
    return out


def histerese(nms, baixo, alto):
    """Bordas fortes (>= alto) + bordas fracas (>= baixo) conectadas às fortes."""
    fortes = nms >= alto
    fracas = nms >= baixo
    atual = fortes
    while True:
        novo = dilatar_3x3(atual) & fracas
        if np.array_equal(novo, atual):
            return atual
        atual = novo


def canny(img, sigma=1.0, baixo=0.08, alto=0.20):
    """Detector de Canny: suavização -> Sobel -> NMS -> histerese.

    Os limiares são absolutos (magnitude do Sobel sobre imagem em [0, 1]),
    para que a densidade de bordas reflita de fato a quantidade de
    descontinuidades na superfície.
    """
    suave = filtro_gaussiano(img, sigma) if sigma > 0 else img
    _, _, mag, ang = gradiente(suave, "sobel")
    nms = supressao_nao_maximos(mag, ang)
    return histerese(nms, baixo, alto), mag, ang
