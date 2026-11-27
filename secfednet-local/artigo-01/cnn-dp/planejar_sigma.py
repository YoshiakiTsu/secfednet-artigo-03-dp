"""Cálculo de sigma via RDP para amostragem de Poisson."""

import argparse
import json
import math

import numpy as np
from scipy.special import gammaln, logsumexp

ORDENS = np.arange(2, 257)


def log_a(q, sigma, alfa):
    if q >= 1.0:
        return alfa * (alfa - 1) / (2 * sigma**2)
    k = np.arange(alfa + 1)
    log_binom = gammaln(alfa + 1) - gammaln(k + 1) - gammaln(alfa - k + 1)
    termos = (log_binom + (alfa - k) * np.log1p(-q) + k * math.log(q)
              + (k * k - k) / (2 * sigma**2))
    return float(logsumexp(termos))


def epsilon(q, sigma, passos, delta):
    if sigma <= 0:
        return math.inf
    rdp = np.array([passos * log_a(q, sigma, int(a)) / (a - 1) for a in ORDENS])
    eps = (rdp - (math.log(delta) + np.log(ORDENS)) / (ORDENS - 1)
           + np.log((ORDENS - 1) / ORDENS))
    return float(np.nanmin(eps))


def calibrar_sigma(q, passos, delta, alvo, tolerancia=0.01):
    baixo, alto = 0.3, 1.0
    while epsilon(q, alto, passos, delta) > alvo:
        baixo, alto = alto, alto * 2
        if alto > 1e5:
            raise ValueError(f"orçamento ε={alvo} baixo demais para q={q:.4g}, passos={passos}")
    while epsilon(q, baixo, passos, delta) <= alvo and baixo > 1e-2:
        alto, baixo = baixo, baixo / 2
    while (alto - baixo) / alto > tolerancia / 10:
        meio = (alto + baixo) / 2
        if epsilon(q, meio, passos, delta) > alvo:
            baixo = meio
        else:
            alto = meio
    return alto


def autoteste():
    for sigma in (0.8, 1.5, 4.0):
        for alfa in (2, 5, 32):
            assert math.isclose(log_a(1.0, sigma, alfa) / (alfa - 1), alfa / (2 * sigma**2), rel_tol=1e-12)
    assert log_a(0.01, 1.0, 8) / 7 < 8 / 2.0
    assert epsilon(0.01, 1.0, 100, 1e-5) < epsilon(0.01, 1.0, 1000, 1e-5)
    assert epsilon(0.01, 2.0, 100, 1e-5) < epsilon(0.01, 1.0, 100, 1e-5)
    sigma = calibrar_sigma(0.02, 300, 1e-4, 2.0)
    assert 1.97 <= epsilon(0.02, sigma, 300, 1e-4) <= 2.0


def planejar(tamanhos, lote, rodadas, epsilons, delta_fator, epocas_locais=1):
    linhas = []
    for i, n in enumerate(tamanhos):
        passos_epoca = math.ceil(n / lote)
        q = 1.0 / passos_epoca
        passos = rodadas * epocas_locais * passos_epoca
        delta = delta_fator / n
        sigmas = {}
        for alvo in epsilons:
            try:
                sigmas[alvo] = calibrar_sigma(q, passos, delta, alvo)
            except ValueError:
                sigmas[alvo] = None
        linhas.append({"cliente": i, "n": n, "q": q, "passos_totais": passos, "delta": delta,
                       "sigma_por_epsilon": sigmas})
    return linhas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tamanhos", type=int, nargs="+", required=True)
    parser.add_argument("--lote", type=int, default=512)
    parser.add_argument("--rodadas", type=int, default=3)
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.5, 1, 2, 4, 8])
    parser.add_argument("--delta-fator", type=float, default=1.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    autoteste()
    linhas = planejar(args.tamanhos, args.lote, args.rodadas, args.epsilons, args.delta_fator)
    if args.json:
        print(json.dumps(linhas, indent=2))
        return
    cab = " | ".join(f"σ p/ ε={e:g}" for e in args.epsilons)
    print(f"| cliente | N | q | passos | δ | {cab} |")
    print("|" + "---|" * (5 + len(args.epsilons)))
    for l in linhas:
        cels = " | ".join("—" if s is None else f"{s:.2f}" for s in l["sigma_por_epsilon"].values())
        print(f"| {l['cliente']} | {l['n']} | {l['q']:.4f} | {l['passos_totais']} | {l['delta']:.1e} | {cels} |")


if __name__ == "__main__":
    main()
