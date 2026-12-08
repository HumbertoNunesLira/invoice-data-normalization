"""Testes da validação cruzada do limiar e do bootstrap em ``main_supersaurus/grupo2.py``.

Rode da raiz do repo:  python -m pytest tests/test_grupo2_cv.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "main_supersaurus"))
import grupo2 as g2  # noqa: E402


@pytest.fixture
def dados():
    """60 pares em 50 clusters: 10 clusters com 2 pares positivos cada, 40 negativos isolados."""
    rng = np.random.default_rng(0)
    cid = np.concatenate([np.repeat(np.arange(10), 2), np.arange(10, 50)])
    y = np.concatenate([np.ones(20, int), np.zeros(40, int)])
    sims = np.where(y == 1, rng.uniform(0.80, 1.0, 60), rng.uniform(0.70, 0.95, 60))
    bloq = np.zeros(60, bool)
    bloq[[0, 25]] = True
    return y, sims, cid, bloq


def test_oof_formato_e_bloqueio(dados):
    y, sims, cid, bloq = dados
    grade = np.round(np.arange(0.80, 0.98 + 1e-9, 0.02), 2)
    pred, limiar, esc = g2.oof_limiar(y, sims, cid, grade=grade, bloqueado=bloq, n_rep=30, k=5)
    assert pred.shape == limiar.shape == (30, 60) and esc.shape == (30, 5)
    assert set(np.unique(limiar)) <= set(grade)
    assert (pred[:, bloq] == 0).all()                                   # bloqueado nunca é match
    assert (pred == ((sims >= limiar) & ~bloq)).all()                   # predição = regra com o limiar do fold


def test_mesmo_cluster_mesmo_fold(dados):
    """Pares do mesmo cluster ficam no mesmo fold, logo recebem o mesmo limiar."""
    y, sims, cid, _ = dados
    _, limiar, _ = g2.oof_limiar(y, sims, cid, grade=np.linspace(0, 1, 50), n_rep=20, k=5)
    for c in range(10):
        a, b = np.flatnonzero(cid == c)
        assert (limiar[:, a] == limiar[:, b]).all()


def test_deterministico_pela_semente(dados):
    y, sims, cid, _ = dados
    a = g2.oof_limiar(y, sims, cid, n_rep=5, seed=7)
    b = g2.oof_limiar(y, sims, cid, n_rep=5, seed=7)
    for x, z in zip(a, b):
        np.testing.assert_array_equal(x, z)


def test_cv_limiar_igual_media_oof(dados):
    y, sims, cid, bloq = dados
    pred, _, _ = g2.oof_limiar(y, sims, cid, bloqueado=bloq, n_rep=25)
    f1 = g2.cv_limiar(y, sims, cid, bloqueado=bloq, n_rep=25)
    np.testing.assert_allclose(f1, g2.f1_por_repeticao(y, pred))


def test_metricas_boot_media_dentro_e_entre_execucoes(dados):
    y, sims, cid, bloq = dados
    pred, _, _ = g2.oof_limiar(y, sims, cid, bloqueado=bloq, n_rep=25)
    vetor = (sims >= 0.9).astype(int)
    obs, dist = g2.f1_boot(y, [pred, vetor], cid, n=200)
    esperado = (g2.f1_por_repeticao(y, pred).mean() + g2.f1_por_repeticao(y, vetor)[0]) / 2
    assert obs == pytest.approx(esperado)
    assert dist.shape == (200,)
    # com uma execução-vetor, igual ao F1 do vetor e pareado entre chamadas (mesma semente)
    o1, d1 = g2.f1_boot(y, [vetor], cid, n=200)
    o2, d2 = g2.f1_boot(y, [vetor], cid, n=200)
    assert o1 == pytest.approx(g2.f1_por_repeticao(y, vetor)[0])
    np.testing.assert_array_equal(d1, d2)


def test_limiar_comum_uma_execucao_igual_oof(dados):
    y, sims, cid, bloq = dados
    pred, _, esc = g2.oof_limiar(y, sims, cid, bloqueado=bloq, n_rep=20)
    pc, ec = g2.oof_limiar_comum(y, [sims], cid, bloqueados=[bloq], n_rep=20)
    np.testing.assert_array_equal(pc[0], pred)
    np.testing.assert_array_equal(ec, esc)


def test_limiar_comum_mesmo_limiar_nas_execucoes(dados):
    y, sims, cid, bloq = dados
    rng = np.random.default_rng(3)
    outra = np.clip(sims + rng.normal(0, 0.05, len(sims)), 0, 1)
    pc, esc = g2.oof_limiar_comum(y, [sims, sims, outra], cid, n_rep=20)
    assert pc.shape == (3, 20, len(y))
    np.testing.assert_array_equal(pc[0], pc[1])            # execuções iguais -> predições iguais
    # em cada fold, as três execuções recebem o mesmo limiar (o escolhido para o fold)
    for r, fold in enumerate(g2._folds_cluster(y, cid, 20, 5, 42)):
        lim = esc[r][fold]
        for e, s_ in enumerate([sims, sims, outra]):
            np.testing.assert_array_equal(pc[e, r], (s_ >= lim).astype(np.int8))
