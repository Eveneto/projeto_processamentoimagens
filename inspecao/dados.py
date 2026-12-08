"""Leitura das bases de imagens (Magnetic Tile Defect ou pasta própria)."""
import os
import glob

import cv2
import numpy as np

CLASSES_MT = {
    "MT_Free": "normal",
    "MT_Blowhole": "porosidade (blowhole)",
    "MT_Crack": "trinca (crack)",
    "MT_Break": "quebra (break)",
    "MT_Fray": "desgaste (fray)",
    "MT_Uneven": "irregularidade (uneven)",
}
EXTENSOES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def ler_imagem(caminho, cinza=True):
    """cv2.imread não aceita caminhos com acentos no Windows; usa imdecode."""
    dados = np.fromfile(caminho, dtype=np.uint8)
    flag = cv2.IMREAD_GRAYSCALE if cinza else cv2.IMREAD_COLOR
    img = cv2.imdecode(dados, flag)
    if img is None:
        raise IOError(f"Não foi possível ler {caminho}")
    return img


def salvar_imagem(caminho, img):
    os.makedirs(os.path.dirname(os.path.abspath(caminho)), exist_ok=True)
    ext = os.path.splitext(caminho)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(caminho)


def carregar_amostra(item, tamanho=256):
    """Lê imagem (e máscara, se existir) redimensionadas para tamanho x tamanho."""
    img = cv2.resize(ler_imagem(item["imagem"]), (tamanho, tamanho), interpolation=cv2.INTER_AREA)
    mascara = None
    if item.get("mascara") and os.path.exists(item["mascara"]):
        m = ler_imagem(item["mascara"])
        mascara = cv2.resize(m, (tamanho, tamanho), interpolation=cv2.INTER_NEAREST) > 127
    return img, mascara


def _agrupar_por_peca(arquivos, folga=200):
    """Os nomes seguem 'expE_num_N': a mesma peça é fotografada em até 6
    exposições (E = 1..6) com números de captura N consecutivos. Imagens cujo
    N difere menos que `folga` do anterior pertencem ao mesmo grupo (peça).
    Unir peças vizinhas por engano só torna a validação mais rigorosa."""
    nums = {f: int(os.path.splitext(os.path.basename(f))[0].split("_num_")[1]) for f in arquivos}
    grupo, atual, anterior = {}, -1, None
    for f in sorted(arquivos, key=nums.get):
        if anterior is None or nums[f] - anterior > folga:
            atual += 1
        grupo[f] = atual
        anterior = nums[f]
    return grupo


def listar_magnetic_tile(raiz, balanceado=True, semente=42):
    """Lista a base Magnetic Tile. Cada imagem .jpg tem uma máscara .png de mesmo nome.

    Com `balanceado=True`, sorteia o mesmo número de imagens normais que o total
    de imagens com defeito (evita que a acurácia seja dominada pela classe normal).
    """
    itens = []
    for pasta, nome in CLASSES_MT.items():
        arquivos = sorted(glob.glob(os.path.join(raiz, pasta, "Imgs", "*.jpg")))
        grupos = _agrupar_por_peca(arquivos) if arquivos else {}
        for f in arquivos:
            itens.append({"imagem": f, "mascara": f[:-4] + ".png",
                          "rotulo": 0 if pasta == "MT_Free" else 1, "classe": nome,
                          "grupo": f"{pasta}_{grupos[f]}"})
    if not itens:
        raise FileNotFoundError(f"Base Magnetic Tile não encontrada em {raiz}")
    if balanceado:
        normais = [i for i in itens if i["rotulo"] == 0]
        defeitos = [i for i in itens if i["rotulo"] == 1]
        rng = np.random.default_rng(semente)
        escolha = rng.choice(len(normais), size=min(len(defeitos), len(normais)), replace=False)
        itens = [normais[i] for i in sorted(escolha)] + defeitos
    return itens


def listar_pasta(raiz):
    """Base própria: raiz/normal/*.jpg e raiz/defeito/*.jpg
    (máscaras opcionais em raiz/mascaras/<mesmo_nome>.png)."""
    itens = []
    for sub, rotulo in (("normal", 0), ("defeito", 1)):
        for f in sorted(glob.glob(os.path.join(raiz, sub, "*"))):
            if f.lower().endswith(EXTENSOES):
                base = os.path.splitext(os.path.basename(f))[0]
                m = os.path.join(raiz, "mascaras", base + ".png")
                itens.append({"imagem": f, "mascara": m if os.path.exists(m) else None,
                              "rotulo": rotulo, "classe": sub, "grupo": f})
    if not itens:
        raise FileNotFoundError(f"Nenhuma imagem em {raiz}/normal ou {raiz}/defeito")
    return itens
