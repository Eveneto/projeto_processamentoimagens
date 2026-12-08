"""Etapa 7 - Avaliação: matriz de confusão, métricas, validação cruzada e Dice/IoU."""
import numpy as np


def matriz_confusao(y, pred):
    """[[VN, FP], [FN, VP]] com 0 = normal e 1 = defeito."""
    m = np.zeros((2, 2), dtype=np.int64)
    for a, b in zip(y, pred):
        m[int(a), int(b)] += 1
    return m


def metricas(y, pred):
    (vn, fp), (fn, vp) = matriz_confusao(y, pred)
    acc = (vp + vn) / max(vp + vn + fp + fn, 1)
    prec = vp / max(vp + fp, 1)
    rec = vp / max(vp + fn, 1)
    esp = vn / max(vn + fp, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {"acuracia": float(acc), "precisao": float(prec), "revocacao": float(rec),
            "especificidade": float(esp), "f1": float(f1),
            "acuracia_balanceada": float((rec + esp) / 2),
            "VP": int(vp), "VN": int(vn), "FP": int(fp), "FN": int(fn)}


def kfold_estratificado(y, k=5, semente=42, grupos=None):
    """Divide os índices em k partições preservando a proporção das classes.

    Com `grupos`, todas as imagens de um mesmo grupo (mesma peça física em
    exposições diferentes) ficam na mesma partição, evitando que o
    classificador seja testado em uma peça que ele já viu no treino.
    """
    rng = np.random.default_rng(semente)
    y = np.asarray(y)
    if grupos is None:
        grupos = np.arange(len(y))
    grupos = np.asarray(grupos)
    folds = [[] for _ in range(k)]
    for classe in np.unique(y):
        idx = np.flatnonzero(y == classe)
        ids = np.unique(grupos[idx])
        rng.shuffle(ids)
        membros = {g: idx[grupos[idx] == g] for g in ids}
        # grupos maiores primeiro, cada um na partição com menos imagens da classe
        ordem = sorted(ids, key=lambda g: -len(membros[g]))
        carga = np.zeros(k)
        for g in ordem:
            f = int(np.argmin(carga + rng.random(k) * 1e-3))
            folds[f].extend(membros[g].tolist())
            carga[f] += len(membros[g])
    todos = np.arange(len(y))
    for i in range(k):
        teste = np.array(sorted(folds[i]))
        treino = np.setdiff1d(todos, teste)
        yield treino, teste


def dice_iou(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    soma = pred.sum() + gt.sum()
    uniao = np.logical_or(pred, gt).sum()
    dice = 2 * inter / soma if soma else 1.0
    iou = inter / uniao if uniao else 1.0
    return float(dice), float(iou)


def curva_roc(y, escores):
    """Pontos (FPR, TPR) variando o limiar sobre os escores, e a AUC (trapézios).

    Escores empatados formam um único ponto da curva (senão a ordem arbitrária
    dos empates distorceria a AUC; o k-NN produz muitos empates).
    """
    escores = np.asarray(escores, dtype=np.float64)
    ordem = np.argsort(-escores, kind="stable")
    s = escores[ordem]
    y = np.asarray(y)[ordem]
    fim = np.concatenate([np.flatnonzero(np.diff(s) != 0), [len(s) - 1]])
    tpr = np.concatenate([[0], np.cumsum(y == 1)[fim] / max((y == 1).sum(), 1)])
    fpr = np.concatenate([[0], np.cumsum(y == 0)[fim] / max((y == 0).sum(), 1)])
    auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))
    return fpr, tpr, auc
