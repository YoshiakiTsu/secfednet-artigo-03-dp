"""Verificação da integração DP-SGD com dados sintéticos."""

import math
import sys
from functools import partial
from unittest.mock import patch

import numpy as np
import torch

import ataque_backdoor as ab
import dp_secfednet as dp
import planejar_sigma as ps
import treinar_cnn as base
from cnn1d import CNN1D

RESULTADOS = []


def checar(nome, condicao, detalhe=""):
    RESULTADOS.append((nome, bool(condicao), detalhe))
    print(("[ OK ] " if condicao else "[FALHA] ") + nome + (f" — {detalhe}" if detalhe else ""), flush=True)


def gerar(rng, n):
    y = (rng.random(n) < 0.25).astype(np.int64)
    x = rng.normal(size=(n, 81)).astype(np.float32)
    x[y == 1, :40] += 3.0
    return x, y


def treinar(x, y, particoes, cfg, xv, yv, seed_modelo=0):
    torch.manual_seed(base.SEED_MODELO + seed_modelo)
    modelo = CNN1D()
    dp.treinar_federado(modelo, x, y, particoes, cfg, 3)
    scores = dp.pontuar(modelo, xv)
    return modelo, dp.metricas_utilidade(scores, yv), scores


def main():
    torch.set_num_threads(2)
    rng = np.random.default_rng(0)
    x, y = gerar(rng, 120000)
    xv, yv = gerar(rng, 4000)
    with patch.object(base.piloto, "CLIENTES", base.CLIENTES):
        particoes, _ = base.distribuir_dirichlet(y, 2305)
    tamanhos = [len(p) for p in particoes]
    print("clientes sintéticos:", tamanhos, flush=True)

    sem_dp = dp.treinar_federado(CNN1D(), x, y, particoes, None, 3)
    checar("baseline roda (rodar_flower sem patch)", sem_dp[1] == {})
    _, m_base, _ = treinar(x, y, particoes, None, xv, yv)
    checar("baseline aprende a tarefa sintética", m_base["macro_f1_05"] > 0.8, f"F1={m_base['macro_f1_05']:.3f}")

    neutro = dp.ConfigDP(clip=dp.SEM_CLIPPING, epsilon=math.inf)
    _, m_neutro, _ = treinar(x, y, particoes, neutro, xv, yv)
    checar("Opacus neutro ≈ baseline", abs(m_neutro["macro_f1_05"] - m_base["macro_f1_05"]) < 0.1,
           f"F1 neutro={m_neutro['macro_f1_05']:.3f} vs base={m_base['macro_f1_05']:.3f}")

    alvo = 8.0
    cfg = dp.ConfigDP(clip=1.0, epsilon=alvo, seed=0)
    registro = {}
    torch.manual_seed(base.SEED_MODELO)
    modelo = CNN1D()
    with patch.object(base, "ClienteCNN", partial(dp.ClienteCNNDP, cfg=cfg, registro=registro)):
        base.rodar_flower(modelo, x, y, particoes, 3)
    resumo = dp.resumo_privacidade(registro)
    eps = [c["epsilon"] for c in resumo["clientes"]]
    checar("ε medido de cada cliente ≈ ε-alvo",
           all(alvo - 0.2 <= e <= alvo + 1e-6 for e in eps), f"ε por cliente={[round(e, 3) for e in eps]}")
    checar("passos de otimização ≈ 3 rodadas x ceil(N/lote) por cliente",
           all(0 <= 3 * math.ceil(c["n"] / base.LOTE) - c["passos"] <= 3 for c in resumo["clientes"]),
           f"passos={[c['passos'] for c in resumo['clientes']]}")

    razoes = []
    for c in resumo["clientes"]:
        q, passos_epoca = dp.taxa_e_passos(c["n"])
        sigma_plan = ps.calibrar_sigma(q, 3 * passos_epoca, c["delta"], alvo)
        razoes.append(sigma_plan / c["sigma"])
    checar("σ do Opacus ≈ planejador independente (±10%)", all(0.9 <= r <= 1.1 for r in razoes),
           f"razões={[round(r, 3) for r in razoes]}")

    fracs = [c["clip_frac"] for c in resumo["clientes"]]
    checar("fração de exemplos cortados medida a cada rodada, em [0,1]",
           all(len(f) == 3 and all(0.0 <= v <= 1.0 for v in f) for f in fracs), f"{[[round(v, 2) for v in f] for f in fracs]}")
    pesos_a = base.parametros(modelo)
    registro_b = {}
    torch.manual_seed(base.SEED_MODELO)
    modelo_b = CNN1D()
    with patch.object(base, "ClienteCNN", partial(dp.ClienteCNNDP, cfg=cfg, registro=registro_b)):
        base.rodar_flower(modelo_b, x, y, particoes, 3)
    iguais = all(np.array_equal(a, b) for a, b in zip(pesos_a, base.parametros(modelo_b)))
    checar("mesma seed => mesmos pesos", iguais)
    cfg2 = dp.ConfigDP(clip=1.0, epsilon=alvo, seed=1)
    registro_c = {}
    torch.manual_seed(base.SEED_MODELO)
    modelo_c = CNN1D()
    with patch.object(base, "ClienteCNN", partial(dp.ClienteCNNDP, cfg=cfg2, registro=registro_c)):
        base.rodar_flower(modelo_c, x, y, particoes, 3)
    checar("seed diferente => pesos diferentes",
           not all(np.array_equal(a, b) for a, b in zip(pesos_a, base.parametros(modelo_c))))

    _, m_forte, _ = treinar(x, y, particoes, dp.ConfigDP(clip=0.1, epsilon=0.5), xv, yv)
    checar("ε=0,5 e C=0,1 não supera o neutro", m_forte["macro_f1_05"] <= m_neutro["macro_f1_05"] + 0.02,
           f"F1 forte={m_forte['macro_f1_05']:.3f} neutro={m_neutro['macro_f1_05']:.3f}")

    cfg_bypass = dp.ConfigDP(clip=1.0, epsilon=alvo, clientes_sem_dp=frozenset({0}))
    reg_bypass = {}
    with patch.object(base, "ClienteCNN", partial(dp.ClienteCNNDP, cfg=cfg_bypass, registro=reg_bypass)):
        base.rodar_flower(CNN1D(), x, y, particoes, 3)
    checar("cliente 0 sem DP tem ε=∞ e os outros ε finito",
           math.isinf(reg_bypass[0].epsilon_atual()) and all(math.isfinite(reg_bypass[i].epsilon_atual()) for i in range(1, 5)))

    srv_livre = dp.ConfigDPServidor(clip=1e6, sigma=0.0)
    est = {}
    torch.manual_seed(base.SEED_MODELO)
    m_srv = CNN1D()
    dp.treinar_federado(m_srv, x, y, particoes, None, 3, cfg_srv=srv_livre, estado_srv=est)
    f1_srv = dp.metricas_utilidade(dp.pontuar(m_srv, xv), yv)["macro_f1_05"]
    checar("servidor sem clipping/ruído aprende (≈ FedAvg)", f1_srv > 0.8 and est["rodadas"] == 3,
           f"F1={f1_srv:.3f}, rodadas={est['rodadas']}")
    srv_corta = dp.ConfigDPServidor(clip=1e-6, sigma=0.0)
    est2 = {}
    dp.treinar_federado(CNN1D(), x, y, particoes, None, 3, cfg_srv=srv_corta, estado_srv=est2)
    checar("clipping do servidor corta todas as atualizações com S minúsculo",
           est2["fracao_cortada"] == [1.0, 1.0, 1.0], f"{est2['fracao_cortada']}")
    eps_z = [dp.epsilon_servidor(z, 3, 1e-5) for z in (0.5, 1.0, 2.0, 4.0)]
    checar("ε do servidor finito e decrescente em z", all(math.isfinite(e) for e in eps_z)
           and all(a > b for a, b in zip(eps_z, eps_z[1:])) and math.isinf(dp.epsilon_servidor(0.0, 3, 1e-5)),
           f"ε(z=0.5,1,2,4)={[round(e, 2) for e in eps_z]}")

    ataque = ab.AtaqueReferencia(clientes_maliciosos=(int(np.argmax(tamanhos)),), taxa_envenenamento=0.5)
    x_env, y_env, info = ataque.preparar_treino(x, y, particoes, seed=0)
    n_env = sum(v["envenenados"] for v in info["envenenados_por_cliente"].values())
    checar("ataque de referência envenena exemplos sem alterar os originais",
           n_env > 0 and int((y_env != y).sum()) == n_env and not np.array_equal(x_env, x),
           f"{n_env} exemplos envenenados")
    modelo_atk, m_atk, _ = treinar(x_env, y_env, particoes, None, xv, yv)
    r = ataque.bsr(lambda a: dp.pontuar(modelo_atk, a), xv, yv, 0.5)
    checar("BSR calculado, em [0,1]", 0.0 <= r["bsr"] <= 1.0 and r["n_bsr"] > 0,
           f"BSR={r['bsr']:.3f} (sem gatilho {r['bsr_sem_gatilho']:.3f})")

    falhas = [n for n, ok, _ in RESULTADOS if not ok]
    print(f"\n{len(RESULTADOS) - len(falhas)}/{len(RESULTADOS)} verificações OK")
    if falhas:
        print("Falhas:", *falhas, sep="\n  - ")
        sys.exit(1)


if __name__ == "__main__":
    main()
