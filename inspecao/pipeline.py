"""Encadeia as etapas do sistema para uma imagem."""
from dataclasses import dataclass, asdict

import numpy as np

from . import preprocessamento as pre
from . import bordas
from . import frequencia as freq
from . import segmentacao as seg
from . import caracteristicas as car


@dataclass
class Configuracao:
    tamanho: int = 256
    roi_razao: float = 0.8          # faixa de borda com média < roi_razao * mediana = fundo
    k_mediana: int = 3
    sigma_gauss: float = 1.0
    d0_frac: float = 0.012          # corte do passa-baixa (fração do tamanho da FFT)
    largura_listras: float = 0.008  # meia-largura do rejeita-faixa das listras (0 = desligado)
    canny_sigma: float = 1.0
    canny_baixo: float = 0.08
    canny_alto: float = 0.20
    k_desvio: float = 3.0
    limiar_min: float = 0.06
    usar_otsu: bool = True
    k_abertura: int = 1             # 1 = sem abertura (a abertura 3x3 apagava trincas finas)
    k_fechamento: int = 5
    area_min: int = 12              # abertura por área: remove componentes menores
    margem: int = 6                 # pixels da borda da imagem ignorados na segmentação
    # regra simples por região (usada quando não há modelo treinado)
    regra_area_min: float = 40.0
    regra_contraste_min: float = 3.0

    def dicionario(self):
        return asdict(self)


def processar(img, cfg=None, modelo=None):
    """Executa todas as etapas e devolve os resultados intermediários,
    as regiões segmentadas, o vetor de características e a decisão."""
    cfg = cfg or Configuracao()
    r = {}

    # 1) Pré-processamento
    p = pre.preprocessar(img, cfg.k_mediana, cfg.sigma_gauss, cfg.roi_razao)
    r.update(p)
    g = p["suavizada"]

    # 2) Bordas
    r["sobel_gx"], r["sobel_gy"], r["sobel_mag"], r["sobel_ang"] = bordas.gradiente(g, "sobel")
    r["laplaciano"] = bordas.laplaciano(g)
    r["canny"], _, _ = bordas.canny(p["normalizada"], cfg.canny_sigma,
                                    cfg.canny_baixo, cfg.canny_alto)
    r["canny"] &= p["roi"]

    # 3) Frequência: fundo = passa-baixa; listras = rejeita-faixa; resíduo = passa-alta
    fq = freq.separar_fundo_e_detalhes(g, cfg.d0_frac, cfg.largura_listras)
    residuo = fq["sem_listras"] - fq["fundo"]
    r["fundo"], r["sem_listras"], r["espectro"] = fq["fundo"], fq["sem_listras"], fq["espectro"]
    r["H_passa_baixa"], r["H_rejeita_listras"], r["residuo"] = (fq["H_passa_baixa"],
                                                               fq["H_rejeita_listras"], residuo)
    r["escuridao"] = np.clip(-residuo, 0.0, None)

    # 4) Segmentação
    s = seg.segmentar_defeitos(residuo, p["roi"], cfg.k_desvio, cfg.limiar_min,
                               cfg.k_abertura, cfg.k_fechamento, cfg.area_min,
                               margem=cfg.margem, usar_otsu=cfg.usar_otsu)
    r["seg"] = s

    # 5) Características (de cada região e da imagem inteira)
    regioes = car.propriedades_regioes(s["rotulos"], s["n_regioes"], r["escuridao"], g,
                                       r["sobel_mag"], r["canny"], r["laplaciano"],
                                       s["sigma_residuo"])
    for reg in regioes:
        reg["tipo"] = car.tipo_defeito(reg)
    r["regioes"] = regioes
    r["vetores_regioes"] = [car.vetor_regiao(reg) for reg in regioes]

    f = {}
    f.update(car.caracteristicas_intensidade(g, "int_"))
    f.update(car.caracteristicas_intensidade(residuo, "res_"))
    f["res_escuridao_p99"] = float(np.percentile(r["escuridao"], 99))
    f["res_escuridao_p999"] = float(np.percentile(r["escuridao"], 99.9))
    f.update(car.caracteristicas_glcm(p["equalizada"]))
    f.update(car.caracteristicas_lbp(g))
    f.update(car.caracteristicas_bordas(r["canny"], r["sobel_mag"], r["sobel_ang"]))
    f.update(freq.caracteristicas_espectrais(g))
    f.update(car.caracteristicas_segmentacao(regioes, g.size))
    r["caracteristicas"] = f

    # 6) Classificação
    if modelo is not None:
        r["decisao"] = modelo.classificar(f, regioes, r["vetores_regioes"])
    else:
        for reg in regioes:
            reg["defeito"] = bool(reg["area"] >= cfg.regra_area_min
                                  and reg["contraste_rel"] >= cfg.regra_contraste_min)
        r["decisao"] = {"tem_defeito": any(reg["defeito"] for reg in regioes)}
    r["tem_defeito"] = bool(r["decisao"]["tem_defeito"])
    return r
