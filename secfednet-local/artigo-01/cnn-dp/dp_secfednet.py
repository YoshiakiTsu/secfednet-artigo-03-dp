"""Integração DP-SGD (Opacus) e DP-FedAvg na CNN-1D do Artigo 01."""

import inspect
import math
import os
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import partial
from unittest.mock import patch

os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")

import numpy as np
import torch
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
from opacus import PrivacyEngine
from opacus.accountants.analysis import rdp as rdp_analise
from opacus.accountants.utils import get_noise_multiplier
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import treinar_cnn as base
from avaliar_clientes import medir_fatia
from cnn1d import CNN1D

SEM_CLIPPING = 1e9
ORDENS_RDP = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64))


@dataclass(frozen=True)
class ConfigDP:
    clip: float
    epsilon: float = math.inf
    sigma: float | None = None
    rodadas: int = 3
    delta_fator: float = 1.0
    accountant: str = "rdp"
    seed: int = 0
    medir_normas: bool = True
    clientes_sem_dp: frozenset = field(default_factory=frozenset)
    otimizador: str = "adam"
    lr: float = base.TAXA
    agregacao: str = "ponderada"


@dataclass(frozen=True)
class ConfigDPServidor:
    clip: float
    sigma: float
    delta: float = 1e-5
    seed: int = 0


def taxa_e_passos(n, lote=None):
    lote = lote or base.LOTE
    passos_epoca = math.ceil(n / lote)
    return 1.0 / passos_epoca, passos_epoca


def resolver_sigma(cfg, n):
    q, passos_epoca = taxa_e_passos(n)
    passos = cfg.rodadas * passos_epoca
    delta = cfg.delta_fator / n
    if cfg.sigma is not None:
        sigma = float(cfg.sigma)
    elif math.isinf(cfg.epsilon):
        sigma = 0.0
    else:
        sigma = float(get_noise_multiplier(target_epsilon=cfg.epsilon, target_delta=delta,
                                           sample_rate=q, steps=passos, accountant=cfg.accountant))
    return sigma, delta, q, passos


class ClienteCNNDP(base.ClienteCNN):
    def __init__(self, numero, x, y, *, cfg, registro):
        super().__init__(numero, x, y)
        self.cfg = cfg
        n = len(self.y)
        self.sigma, self.delta, self.q, self.passos_previstos = resolver_sigma(cfg, n)
        self.usa_dp = numero not in cfg.clientes_sem_dp
        if not self.usa_dp:
            self.sigma = 0.0
        self.engine = PrivacyEngine(accountant=cfg.accountant)
        self.rodadas_feitas = 0
        self.passos_feitos = 0
        self.diag = {"clip_frac": [], "norma_mediana": []}
        registro[numero] = self

    def epsilon_atual(self):
        if not self.usa_dp or self.sigma == 0.0:
            return math.inf
        return float(self.engine.get_epsilon(self.delta))

    def fit(self, novos_parametros, config):
        cfg = self.cfg
        if not self.usa_dp:
            if cfg.otimizador == "adam" and math.isclose(cfg.lr, base.TAXA):
                return super().fit(novos_parametros, config)
            base.carregar_parametros(self.modelo, novos_parametros)
            self.modelo.train()
            if cfg.otimizador == "sgd":
                otim = torch.optim.SGD(self.modelo.parameters(), lr=cfg.lr, momentum=0, weight_decay=0)
            else:
                otim = torch.optim.Adam(self.modelo.parameters(), lr=cfg.lr)
            bce = nn.BCEWithLogitsLoss()
            seed = base.SEED_MODELO + 100 * int(config["rodada"]) + self.numero
            gerador = torch.Generator().manual_seed(seed)
            total = len(self.y)
            acumulada = 0.0
            for indices in torch.randperm(total, generator=gerador).split(base.LOTE):
                otim.zero_grad(set_to_none=True)
                logits, _ = self.modelo(self.x[indices])
                perda = bce(logits, self.y[indices])
                if not torch.isfinite(perda):
                    raise ArithmeticError(f"Perda não finita no cliente {self.numero}")
                perda.backward()
                otim.step()
                acumulada += perda.item() * len(indices)
            return base.parametros(self.modelo), total, {"perda": acumulada / total}
        rodada = int(config["rodada"])
        semente = base.SEED_MODELO + 100 * rodada + self.numero + 1_000_003 * cfg.seed

        modelo = CNN1D()
        base.carregar_parametros(modelo, novos_parametros)
        modelo.train()
        if cfg.otimizador == "sgd":
            otimizador = torch.optim.SGD(modelo.parameters(), lr=cfg.lr, momentum=0, weight_decay=0)
        else:
            otimizador = torch.optim.Adam(modelo.parameters(), lr=cfg.lr)
        gerador = torch.Generator().manual_seed(semente)
        carregador = DataLoader(TensorDataset(self.x, self.y), batch_size=base.LOTE,
                                shuffle=True, generator=gerador)
        argumentos = dict(module=modelo, optimizer=otimizador, data_loader=carregador,
                          noise_multiplier=self.sigma, max_grad_norm=cfg.clip, poisson_sampling=True)
        if "noise_generator" in inspect.signature(self.engine.make_private).parameters:
            argumentos["noise_generator"] = torch.Generator().manual_seed(semente + 7)
        modelo_dp, otim_dp, carregador_dp = self.engine.make_private(**argumentos)
        taxa = getattr(carregador_dp, "sample_rate", None)
        assert taxa is None or math.isclose(taxa, self.q)

        bce = nn.BCEWithLogitsLoss()
        acumulada, vistos, cortados, normas_vistas, medianas = 0.0, 0, 0, 0, []
        for xb, yb in carregador_dp:
            if len(yb) == 0:
                continue
            otim_dp.zero_grad(set_to_none=True)
            logits, _ = modelo_dp(xb)
            perda = bce(logits, yb)
            if not torch.isfinite(perda):
                raise ArithmeticError(f"Perda não finita no cliente {self.numero}")
            perda.backward()
            if cfg.medir_normas:
                quadrados = sum(p.grad_sample.reshape(len(yb), -1).pow(2).sum(dim=1)
                                for p in modelo.parameters())
                normas = quadrados.sqrt()
                cortados += int((normas > cfg.clip).sum())
                normas_vistas += len(yb)
                medianas.append(float(normas.median()))
            otim_dp.step()
            acumulada += perda.item() * len(yb)
            vistos += len(yb)
            self.passos_feitos += 1
        self.rodadas_feitas += 1
        if normas_vistas:
            self.diag["clip_frac"].append(cortados / normas_vistas)
            self.diag["norma_mediana"].append(float(np.median(medianas)))
        metricas = {"perda": acumulada / max(vistos, 1)}
        return base.parametros(modelo), len(self.y), metricas


def epsilon_servidor(sigma, rodadas, delta):
    if sigma <= 0:
        return math.inf
    rdp = rdp_analise.compute_rdp(q=1.0, noise_multiplier=sigma, steps=rodadas, orders=ORDENS_RDP)
    return float(rdp_analise.get_privacy_spent(orders=ORDENS_RDP, rdp=rdp, delta=delta)[0])


class FedAvgDPServidor(base.FedAvgLocal):
    def __init__(self, *args, cfg_srv, estado, **kwargs):
        super().__init__(*args, **kwargs)
        self.cfg_srv = cfg_srv
        self.estado = estado
        self._globais = None
        self.estado.update({"rodadas": 0, "fracao_cortada": [], "norma_mediana": [], "clientes": 0})

    def configure_fit(self, server_round, parameters, client_manager):
        self._globais = parameters_to_ndarrays(parameters)
        return super().configure_fit(server_round, parameters, client_manager)

    def aggregate_fit(self, server_round, results, failures):
        if failures:
            raise RuntimeError(f"Flower, rodada {server_round}: {failures!r}")
        if {proxy.cid for proxy, _ in results} != {str(i) for i in range(base.CLIENTES)}:
            raise RuntimeError(f"Flower recebeu um conjunto incompleto de clientes na rodada {server_round}")
        cfg = self.cfg_srv
        resultados = sorted(results, key=lambda r: r[0].cid)
        globais = [g.astype(np.float64) for g in self._globais]
        cortadas, normas = [], []
        for _, ajuste in resultados:
            novos = parameters_to_ndarrays(ajuste.parameters)
            delta = [n.astype(np.float64) - g for n, g in zip(novos, globais)]
            norma = math.sqrt(sum(float((d ** 2).sum()) for d in delta))
            fator = min(1.0, cfg.clip / (norma + 1e-12))
            cortadas.append([d * fator for d in delta])
            normas.append(norma)
        m = len(cortadas)
        rng = np.random.default_rng(1_000_003 * cfg.seed + server_round)
        desvio = cfg.sigma * cfg.clip / m
        novos_globais = []
        for i, g in enumerate(globais):
            media = sum(c[i] for c in cortadas) / m
            ruido = rng.normal(0.0, desvio, size=g.shape) if desvio > 0 else 0.0
            novos_globais.append((g + media + ruido).astype(self._globais[i].dtype))
        self.estado["rodadas"] += 1
        self.estado["clientes"] = m
        self.estado["fracao_cortada"].append(sum(n > cfg.clip for n in normas) / m)
        self.estado["norma_mediana"].append(float(np.median(normas)))
        metricas = {}
        if self.fit_metrics_aggregation_fn:
            metricas = self.fit_metrics_aggregation_fn([(r.num_examples, r.metrics) for _, r in resultados])
        return ndarrays_to_parameters(novos_globais), metricas


def resumo_privacidade_servidor(estado, cfg_srv):
    if not estado:
        return {}
    return {"nivel": "cliente", "eps": epsilon_servidor(cfg_srv.sigma, estado["rodadas"], cfg_srv.delta),
            "delta": cfg_srv.delta, "sigma": cfg_srv.sigma, "clip": cfg_srv.clip,
            "clientes": estado["clientes"], "rodadas": estado["rodadas"],
            "fracao_cortada": estado["fracao_cortada"], "norma_mediana": estado["norma_mediana"]}


class FedAvgUniforme(base.FedAvgLocal):
    def aggregate_fit(self, server_round, results, failures):
        if failures:
            raise RuntimeError(f"Flower, rodada {server_round}: {failures!r}")
        if {proxy.cid for proxy, _ in results} != {str(i) for i in range(base.CLIENTES)}:
            raise RuntimeError(f"Flower recebeu um conjunto incompleto de clientes na rodada {server_round}")
        resultados = sorted(results, key=lambda r: int(r[0].cid))
        arrays = [parameters_to_ndarrays(r.parameters) for _, r in resultados]
        novos = [np.mean(np.stack(camada), axis=0).astype(camada[0].dtype)
                 for camada in zip(*arrays, strict=True)]
        metricas = {}
        if self.fit_metrics_aggregation_fn:
            metricas = self.fit_metrics_aggregation_fn([(r.num_examples, r.metrics) for _, r in resultados])
        return ndarrays_to_parameters(novos), metricas


def treinar_federado(modelo, x, y, particoes, cfg=None, rodadas=None, cfg_srv=None, estado_srv=None,
                     otimizador="adam", lr=base.TAXA, agregacao="ponderada"):
    rodadas = rodadas or (cfg.rodadas if cfg else 3)
    if cfg is not None:
        otimizador = cfg.otimizador
        lr = cfg.lr
        agregacao = cfg.agregacao
    registro = {}
    with ExitStack() as pilha:
        if cfg is not None:
            pilha.enter_context(patch.object(base, "ClienteCNN", partial(ClienteCNNDP, cfg=cfg, registro=registro)))
        elif otimizador != "adam" or not math.isclose(lr, base.TAXA):
            cfg_base = ConfigDP(clip=SEM_CLIPPING, epsilon=math.inf, rodadas=rodadas, otimizador=otimizador,
                                lr=lr, agregacao=agregacao, clientes_sem_dp=frozenset(range(base.CLIENTES)))
            pilha.enter_context(patch.object(base, "ClienteCNN",
                                             partial(ClienteCNNDP, cfg=cfg_base, registro={})))
        if cfg_srv is not None:
            estado = estado_srv if estado_srv is not None else {}
            pilha.enter_context(patch.object(base, "FedAvgLocal",
                                             partial(FedAvgDPServidor, cfg_srv=cfg_srv, estado=estado)))
        elif agregacao == "uniforme":
            pilha.enter_context(patch.object(base, "FedAvgLocal", FedAvgUniforme))
        historico = base.rodar_flower(modelo, x, y, particoes, rodadas)
    return historico, registro


def resumo_privacidade(registro):
    if not registro:
        return {"eps_max": math.inf, "eps_medio": math.inf, "clientes": []}
    clientes = []
    for numero in sorted(registro):
        c = registro[numero]
        clientes.append({"cliente": numero, "n": len(c.y), "q": c.q, "sigma": c.sigma, "delta": c.delta,
                         "passos": c.passos_feitos, "epsilon": c.epsilon_atual(),
                         "clip_frac": c.diag["clip_frac"], "norma_mediana": c.diag["norma_mediana"]})
    eps = [c["epsilon"] for c in clientes]
    return {"eps_max": max(eps), "eps_medio": float(np.mean(eps)), "clientes": clientes}


@torch.inference_mode()
def pontuar(modelo, x):
    modelo.eval()
    return torch.cat([torch.sigmoid(modelo(lote)[0])
                      for lote in torch.from_numpy(x).split(base.LOTE)]).numpy()


def metricas_utilidade(scores, y, calibrar_fn=None, fpr_max=0.01):
    m = medir_fatia(y, scores >= 0.5)
    mat_05 = m["matriz_real_por_previsto"]
    saida = {"macro_f1_05": m["macro_f1_binario"], "recall_05": m["recall_ddos"], "fpr_05": m["fpr"],
             "matriz_05": mat_05, "fn_ddos_05": int(mat_05[1][0]), "fp_benign_05": int(mat_05[0][1]),
             "suporte": m["suporte"]}
    if calibrar_fn is not None:
        c = calibrar_fn(scores.astype(np.float64), y, fpr_max)
        mat_cal = c["matriz_real_por_previsto"]
        saida.update({"macro_f1_cal": c["macro_f1_binario"], "recall_cal": c["recall_ddos"],
                      "fpr_cal": c["fpr"], "limiar_cal": c["limiar"],
                      "matriz_cal": mat_cal, "fn_ddos_cal": int(mat_cal[1][0]),
                      "fp_benign_cal": int(mat_cal[0][1])})
    return saida
