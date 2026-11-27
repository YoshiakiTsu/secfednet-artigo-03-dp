"""Executa a grade de experimentos DP-SGD na validação interna."""

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np

SEM_CLIPPING = 1e9


def rotulo_config(tipo, epsilon=None, sigma=None, clip=None):
    c = "inf" if clip is None or clip >= SEM_CLIPPING else f"{clip:g}"
    if tipo == "baseline_aluno1":
        return tipo
    if tipo == "opacus_neutro":
        return tipo
    if tipo == "clip_so":
        return f"clip_so_C{c}"
    if tipo == "dp_eps":
        return f"dp_e{epsilon:g}_C{c}"
    if tipo == "dp_srv":
        return f"dp_srv_z{sigma:g}_S{clip:g}"
    return f"dp_s{sigma:g}_C{c}"


def lista_configs(modo, epsilons, clips, sigmas, srv_clips=(), srv_sigmas=()):
    configs = [{"id": "baseline_aluno1", "tipo": "baseline_aluno1", "clip": None, "epsilon": math.inf,
                "sigma": 0.0},
               {"id": "opacus_neutro", "tipo": "opacus_neutro", "clip": SEM_CLIPPING,
                "epsilon": math.inf, "sigma": 0.0}]
    for c in clips:
        configs.append({"id": rotulo_config("clip_so", clip=c), "tipo": "clip_so", "clip": c,
                        "epsilon": math.inf, "sigma": 0.0})
    if modo == "epsilon":
        for e, c in itertools.product([e for e in epsilons if math.isfinite(e)], clips):
            configs.append({"id": rotulo_config("dp_eps", epsilon=e, clip=c), "tipo": "dp_eps",
                            "clip": c, "epsilon": e, "sigma": None})
    else:
        for s, c in itertools.product(sigmas, clips):
            configs.append({"id": rotulo_config("dp_sig", sigma=s, clip=c), "tipo": "dp_sig",
                            "clip": c, "epsilon": None, "sigma": s})
    for z, c in itertools.product(srv_sigmas, srv_clips):
        configs.append({"id": rotulo_config("dp_srv", sigma=z, clip=c), "tipo": "dp_srv",
                        "clip": c, "epsilon": None, "sigma": z})
    return configs


def chave(config_id, seed, ataque):
    return f"{config_id}|{seed}|{ataque}"


def ler_feitos(caminho):
    feitos = set()
    if caminho.exists():
        for linha in caminho.read_text(encoding="utf-8").splitlines():
            if linha.strip():
                r = json.loads(linha)
                feitos.add(chave(r["config"], r["seed"], r["ataque"]))
    return feitos


def json_seguro(obj):
    if isinstance(obj, float):
        return "inf" if math.isinf(obj) and obj > 0 else "nan" if math.isnan(obj) else obj
    if isinstance(obj, dict):
        return {k: json_seguro(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_seguro(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return json_seguro(obj.item())
    return obj


def executar(args):
    import random
    from unittest.mock import patch

    import torch

    import dp_secfednet as dp
    import treinar_cnn as base
    import validar_mu as val
    from ataque_backdoor import carregar_ataque
    from cnn1d import CNN1D

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)

    if args.protocolo_base == "fedavg_sgd_20":
        args.rodadas = 20
        args.otimizador = "sgd"
        args.lr = 0.01
        args.agregacao = "uniforme"
    elif args.protocolo_base == "fedavg_adam_3":
        args.rodadas = 3
        args.otimizador = "adam"
        args.lr = 0.001
        args.agregacao = "ponderada"

    protocolo, _, _, x, xv, y, yv, _, _ = val.carregar_ajuste_validacao(args.dados, args.particao)
    with patch.object(base.piloto, "CLIENTES", base.CLIENTES):
        particoes, _ = base.distribuir_dirichlet(y, protocolo["seed_clientes"])
    assert np.array_equal(np.sort(np.concatenate(particoes)), np.arange(len(y)))
    print(f"protocolo={args.protocolo_base} ({args.otimizador} lr={args.lr} {args.agregacao} r={args.rodadas}) "
          f"ajuste={len(y)} validação={len(yv)} clientes={[len(p) for p in particoes]}", flush=True)

    ataque = carregar_ataque(args.ataque, args.ataque_args)
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=args.retomar)
    arquivo = saida / "resultados.jsonl"
    (saida / "argumentos.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    feitos = ler_feitos(arquivo) if args.retomar else set()

    configs = lista_configs(args.modo, args.epsilons, args.clips, args.sigmas,
                            args.srv_clips, args.srv_sigmas)
    if args.apenas:
        configs = [c for c in configs if any(c["id"].startswith(p) for p in args.apenas)]
    total = len(configs) * len(args.seeds)
    feito = 0
    for config, seed in itertools.product(configs, args.seeds):
        feito += 1
        if chave(config["id"], seed, ataque.nome) in feitos:
            continue
        inicio = time.perf_counter()
        random.seed(base.SEED_MODELO + seed)
        torch.manual_seed(base.SEED_MODELO + seed)
        x_env, y_env, info_ataque = ataque.preparar_treino(x, y, particoes, seed)
        modelo = CNN1D()

        cfg_srv, estado_srv = None, {}
        if config["tipo"] == "baseline_aluno1":
            cfg = None
        elif config["tipo"] == "dp_srv":
            cfg = None
            cfg_srv = dp.ConfigDPServidor(clip=config["clip"], sigma=config["sigma"],
                                          delta=args.delta_servidor, seed=seed)
        else:
            cfg = dp.ConfigDP(clip=config["clip"], epsilon=config["epsilon"] if config["epsilon"] is not None
                              else math.inf, sigma=config["sigma"] if config["tipo"] == "dp_sig" else None,
                              rodadas=args.rodadas, delta_fator=args.delta_fator,
                              accountant=args.accountant, seed=seed,
                              medir_normas=not args.sem_normas,
                              clientes_sem_dp=frozenset(args.clientes_sem_dp),
                              otimizador=args.otimizador, lr=args.lr, agregacao=args.agregacao)
        try:
            historico, registro = dp.treinar_federado(modelo, x_env, y_env, particoes, cfg, args.rodadas,
                                                      cfg_srv=cfg_srv, estado_srv=estado_srv,
                                                      otimizador=args.otimizador, lr=args.lr,
                                                      agregacao=args.agregacao)
        except ValueError as erro:
            if "budget" not in str(erro).lower():
                raise
            print(f"[{feito}/{total}] {config['id']} seed={seed}: PULADO ({erro})", flush=True)
            continue
        scores = dp.pontuar(modelo, xv)
        linha = {"config": config["id"], "tipo": config["tipo"], "clip": config["clip"],
                 "eps_alvo": config["epsilon"], "sigma_alvo": config["sigma"], "seed": seed,
                 "ataque": ataque.nome, "modo": args.modo, "rodadas": args.rodadas,
                 "protocolo_base": args.protocolo_base, "otimizador": args.otimizador,
                 "lr": args.lr, "agregacao": args.agregacao,
                 "delta_fator": args.delta_fator, "accountant": args.accountant,
                 "clientes_sem_dp": sorted(args.clientes_sem_dp), "info_ataque": info_ataque,
                 **dp.metricas_utilidade(scores, yv, val.calibrar),
                 **ataque.bsr(lambda a: dp.pontuar(modelo, a), xv, yv, 0.5),
                 "privacidade": dp.resumo_privacidade(registro),
                 "privacidade_servidor": dp.resumo_privacidade_servidor(estado_srv, cfg_srv) if cfg_srv else {},
                 "perda_final": historico["perda"][-1][1], "tempo_s": time.perf_counter() - inicio}
        if cfg_srv:
            linha["privacidade"] = {"eps_max": linha["privacidade_servidor"]["eps"],
                                    "eps_medio": linha["privacidade_servidor"]["eps"], "clientes": [],
                                    "nivel": "cliente"}
        with arquivo.open("a", encoding="utf-8") as f:
            f.write(json.dumps(json_seguro(linha), ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
        eps = linha["privacidade"]["eps_max"]
        print(f"[{feito}/{total}] {config['id']} seed={seed} ε_max={eps:.3g} "
              f"F1@0.5={linha['macro_f1_05']:.4f} F1@cal={linha.get('macro_f1_cal', float('nan')):.4f} "
              f"rec@FPR1%={linha.get('recall_cal', float('nan')):.4f} FN={linha.get('fn_ddos_cal', -1)} "
              f"BSR={linha.get('bsr', float('nan')):.3f} ({linha['tempo_s']:.0f}s)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dados", type=Path)
    p.add_argument("particao", type=Path)
    p.add_argument("saida", type=Path)
    p.add_argument("--modo", choices=("epsilon", "sigma"), default="epsilon")
    p.add_argument("--epsilons", type=float, nargs="+", default=[0.5, 1, 2, 4, 8])
    p.add_argument("--clips", type=float, nargs="+", default=[0.1, 0.5, 1.0, 5.0])
    p.add_argument("--sigmas", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--protocolo-base", choices=("custom", "fedavg_adam_3", "fedavg_sgd_20"),
                   default="custom")
    p.add_argument("--rodadas", type=int, default=3)
    p.add_argument("--otimizador", choices=("adam", "sgd"), default="adam")
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--agregacao", choices=("ponderada", "uniforme"), default="ponderada")
    p.add_argument("--delta-fator", type=float, default=1.0)
    p.add_argument("--accountant", choices=("rdp", "prv"), default="rdp")
    p.add_argument("--ataque", default="nenhum")
    p.add_argument("--ataque-args", default=None)
    p.add_argument("--clientes-sem-dp", type=int, nargs="*", default=[])
    p.add_argument("--srv-clips", type=float, nargs="*", default=[])
    p.add_argument("--srv-sigmas", type=float, nargs="*", default=[])
    p.add_argument("--delta-servidor", type=float, default=1e-5)
    p.add_argument("--apenas", nargs="*")
    p.add_argument("--sem-normas", action="store_true")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--retomar", action="store_true")
    executar(p.parse_args())


if __name__ == "__main__":
    main()
