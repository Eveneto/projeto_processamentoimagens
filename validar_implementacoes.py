"""Compara as implementações feitas do zero com as funções equivalentes do OpenCV/numpy.

Uso: python validar_implementacoes.py
"""
import time

import cv2
import numpy as np

from inspecao import preprocessamento as pre, bordas, frequencia as freq, segmentacao as seg


def comparar(nome, a, b, tol):
    a = np.asarray(a) if np.iscomplexobj(a) else np.asarray(a, dtype=np.float64)
    b = np.asarray(b) if np.iscomplexobj(b) else np.asarray(b, dtype=np.float64)
    erro = float(np.max(np.abs(a - b)))
    status = "OK " if erro <= tol else "FALHOU"
    print(f"[{status}] {nome:<40s} erro máximo = {erro:.2e}")
    return erro <= tol


def main():
    rng = np.random.default_rng(0)
    img8 = cv2.GaussianBlur((rng.random((256, 256)) * 255).astype(np.uint8), (0, 0), 2)
    img8 = cv2.normalize(img8, None, 0, 255, cv2.NORM_MINMAX)
    img = img8.astype(np.float64) / 255.0
    ok = True
    t0 = time.time()

    g_meu = pre.filtro_gaussiano(img, 1.5)
    k = 2 * int(np.ceil(3 * 1.5)) + 1
    g_cv = cv2.GaussianBlur(img, (k, k), 1.5, borderType=cv2.BORDER_REFLECT_101)
    ok &= comparar("Filtro gaussiano (sigma=1.5)", g_meu, g_cv, 1e-6)

    m_meu = pre.filtro_mediana(img8.astype(np.float64), 5)
    m_cv = cv2.medianBlur(img8, 5)
    # o OpenCV replica a borda (BORDER_REPLICATE); comparamos só o interior
    ok &= comparar("Filtro da mediana 5x5 (interior)", m_meu[2:-2, 2:-2], m_cv[2:-2, 2:-2], 0)

    e_meu = np.round(pre.equalizar_histograma(img) * 255)
    e_cv = cv2.equalizeHist(img8)
    ok &= comparar("Equalização de histograma", e_meu, e_cv, 1)

    gx, gy, _, _ = bordas.gradiente(img, "sobel")
    ok &= comparar("Sobel gx", gx, cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3), 1e-9)
    ok &= comparar("Sobel gy", gy, cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3), 1e-9)
    ok &= comparar("Laplaciano", bordas.laplaciano(img),
                   cv2.Laplacian(img, cv2.CV_64F, ksize=1), 1e-9)

    c_meu, _, _ = bordas.canny(img, sigma=0, baixo=0.3, alto=0.6)
    c_cv = cv2.Canny(img8, 0.3 * 255, 0.6 * 255, L2gradient=True) > 0
    concord = (c_meu == c_cv).mean()
    print(f"[{'OK ' if concord > 0.97 else 'FALHOU'}] {'Canny (concordância de pixels)':<40s} {concord:.2%}")
    ok &= concord > 0.97

    x = rng.random((64, 128))
    ok &= comparar("FFT 2D", freq.fft2(x), np.fft.fft2(x), 1e-8)
    ok &= comparar("FFT 2D inversa", np.real(freq.ifft2(freq.fft2(x))), x, 1e-10)
    ok &= comparar("fftshift", freq.fftshift(x), np.fft.fftshift(x), 0)

    t_meu = seg.limiar_otsu(img8.astype(np.float64), bins=256, faixa=(0, 256))
    t_cv, _ = cv2.threshold(img8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ok &= comparar("Otsu (limiar)", np.floor(t_meu), t_cv, 1)

    b = img > 0.6
    el = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    ok &= comparar("Dilatação 5x5", seg.dilatacao(b, 5), cv2.dilate(b.astype(np.uint8), el), 0)
    ok &= comparar("Erosão 5x5", seg.erosao(b, 5)[2:-2, 2:-2],
                   cv2.erode(b.astype(np.uint8), el)[2:-2, 2:-2], 0)

    _, n_meu = seg.rotular_componentes(b)
    n_cv, _ = cv2.connectedComponents(b.astype(np.uint8), connectivity=8)
    ok &= comparar("Componentes conexos (quantidade)", n_meu, n_cv - 1, 0)

    print(f"\nTempo total: {time.time() - t0:.2f} s")
    print("TODAS AS VALIDAÇÕES PASSARAM" if ok else "HÁ DIVERGÊNCIAS")


if __name__ == "__main__":
    main()
