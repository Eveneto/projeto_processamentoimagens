"""Etapa 6 - Classificação: regras simples e k-NN (implementados do zero)."""
import numpy as np


class Padronizador:
    """Escore-z: x' = (x - media) / desvio, ajustado só no conjunto de treino."""

    def ajustar(self, X):
        self.media = X.mean(axis=0)
        self.desvio = X.std(axis=0) + 1e-9
        return self

    def transformar(self, X):
        return (X - self.media) / self.desvio


def escore_fisher(X, y):
    """F = (mu1 - mu0)^2 / (var1 + var0): separabilidade de cada característica."""
    a, b = X[y == 0], X[y == 1]
    return (a.mean(0) - b.mean(0)) ** 2 / (a.var(0) + b.var(0) + 1e-12)


class KNN:
    """k vizinhos mais próximos com distância euclidiana.

    Voto balanceado: cada vizinho vota com peso 1 / (nº de amostras da sua
    classe no treino). Sem isso, a classe majoritária (ex.: regiões normais,
    ~90% das candidatas) dominaria qualquer vizinhança.
    """

    def __init__(self, k=5, n_caracteristicas=12, balanceado=True):
        self.k = k
        self.n_caracteristicas = n_caracteristicas
        self.balanceado = balanceado

    def ajustar(self, X, y, nomes=None):
        self.pad = Padronizador().ajustar(X)
        Xp = self.pad.transformar(X)
        f = escore_fisher(Xp, y)
        n = min(self.n_caracteristicas or X.shape[1], X.shape[1])
        self.selecionadas = np.argsort(f)[::-1][:n]
        self.nomes_selecionados = [nomes[i] for i in self.selecionadas] if nomes else None
        self.X = Xp[:, self.selecionadas]
        self.y = y.astype(np.int64)
        contagem = np.bincount(self.y, minlength=2).astype(np.float64)
        self.peso_classe = 1.0 / np.maximum(contagem, 1) if self.balanceado else np.ones(2)
        return self

    def _preparar(self, X):
        return self.pad.transformar(X)[:, self.selecionadas]

    def probabilidade(self, X):
        Q = self._preparar(X)
        # ||q - x||^2 = ||q||^2 + ||x||^2 - 2 q.x (vetorizado)
        d2 = (Q ** 2).sum(1)[:, None] + (self.X ** 2).sum(1)[None, :] - 2 * Q @ self.X.T
        idx = np.argsort(d2, axis=1)[:, :self.k]
        pesos = self.peso_classe[self.y[idx]]
        votos_defeito = (pesos * (self.y[idx] == 1)).sum(1)
        return votos_defeito / pesos.sum(1)

    def prever(self, X):
        return (self.probabilidade(X) >= 0.5).astype(np.int64)


class ClassificadorRegras:
    """Regra: a imagem tem defeito se existir uma região com
    área >= A_min E contraste relativo ao entorno >= C_min.

    Os limiares são escolhidos por busca em grade maximizando a acurácia
    balanceada no treino (o F1 favorece a solução trivial "tudo é defeito").
    """

    CHAVE = "contraste_rel"

    def __init__(self, area_min=40, contraste_min=3.0):
        self.area_min = area_min
        self.contraste_min = contraste_min

    def regiao_defeituosa(self, r):
        return r["area"] >= self.area_min and r[self.CHAVE] >= self.contraste_min

    @classmethod
    def _decidir(cls, regioes_img, a_min, c_min):
        return int(any(r["area"] >= a_min and r[cls.CHAVE] >= c_min for r in regioes_img))

    def prever(self, lista_regioes):
        return np.array([self._decidir(r, self.area_min, self.contraste_min)
                         for r in lista_regioes], dtype=np.int64)

    def ajustar(self, lista_regioes, y):
        areas = np.array([r["area"] for rs in lista_regioes for r in rs] or [0])
        contr = np.array([r[self.CHAVE] for rs in lista_regioes for r in rs] or [0])
        cand_a = np.unique(np.percentile(areas, np.linspace(0, 95, 25)).round())
        cand_c = np.unique(np.percentile(contr, np.linspace(0, 95, 25)).round(3))
        melhor = (-1.0, self.area_min, self.contraste_min)
        for a in cand_a:
            for c in cand_c:
                pred = np.array([self._decidir(rs, a, c) for rs in lista_regioes])
                rec = np.mean(pred[y == 1] == 1)
                esp = np.mean(pred[y == 0] == 0)
                ba = (rec + esp) / 2
                if ba > melhor[0]:
                    melhor = (ba, float(a), float(c))
        _, self.area_min, self.contraste_min = melhor
        return self


def escore_regioes(probs_por_imagem):
    """Escore da imagem = maior probabilidade de defeito entre suas regiões (0 se não há)."""
    return np.array([p.max() if len(p) else 0.0 for p in probs_por_imagem])


class ModeloInspecao:
    """Modelo final: k-NN de regiões + k-NN da imagem (fusão pela média das probabilidades).

    Os limiares de decisão foram calibrados na validação cruzada (máxima
    acurácia balanceada).
    """

    def __init__(self, knn_imagem, knn_regiao, regra, nomes_imagem,
                 limiar_imagem=0.5, limiar_regiao=0.5, limiar_fusao=0.5):
        self.knn_imagem = knn_imagem
        self.knn_regiao = knn_regiao
        self.regra = regra
        self.nomes_imagem = nomes_imagem
        self.limiar_imagem = limiar_imagem
        self.limiar_regiao = limiar_regiao
        self.limiar_fusao = limiar_fusao

    def classificar(self, caracteristicas, regioes, vetores_regioes):
        x = np.array([[caracteristicas[n] for n in self.nomes_imagem]])
        p_img = float(self.knn_imagem.probabilidade(x)[0])
        if regioes:
            p_reg = self.knn_regiao.probabilidade(np.array(vetores_regioes))
            for reg, p in zip(regioes, p_reg):
                reg["prob_defeito"] = float(p)
                reg["defeito"] = bool(p >= self.limiar_regiao)
            p_reg_max = float(p_reg.max())
        else:
            p_reg_max = 0.0
        p_fusao = (p_img + p_reg_max) / 2
        return {"p_imagem": p_img, "p_regioes": p_reg_max, "p_fusao": p_fusao,
                "tem_defeito": p_fusao >= self.limiar_fusao}
