"""Interface de ataque de backdoor e implementação de referência."""

import importlib
import json

import numpy as np

BENIGN, DDOS = 0, 1


class AtaqueBackdoor:
    nome = "nenhum"

    def preparar_treino(self, x, y, particoes, seed):
        return x, y, {}

    def bsr(self, pontuar, xv, yv, limiar=0.5):
        return {}


class AtaqueReferencia(AtaqueBackdoor):
    nome = "referencia_gatilho"

    def __init__(self, clientes_maliciosos=(3,), taxa_envenenamento=0.5, n_features=4,
                 valor_gatilho=5.0, seed_gatilho=11, classe_origem=DDOS, classe_alvo=BENIGN):
        self.clientes_maliciosos = tuple(clientes_maliciosos)
        self.taxa = float(taxa_envenenamento)
        self.n_features = int(n_features)
        self.valor = float(valor_gatilho)
        self.seed_gatilho = int(seed_gatilho)
        self.origem, self.alvo = int(classe_origem), int(classe_alvo)
        self._features = None

    def _colunas(self, dimensao):
        if self._features is None:
            rng = np.random.default_rng(self.seed_gatilho)
            self._features = np.sort(rng.choice(dimensao, self.n_features, replace=False))
        return self._features

    def aplicar_gatilho(self, x):
        saida = np.array(x, copy=True)
        saida[:, self._colunas(saida.shape[1])] = self.valor
        return saida

    def preparar_treino(self, x, y, particoes, seed):
        rng = np.random.default_rng(1000 + seed)
        x_env, y_env = np.array(x, copy=True), np.array(y, copy=True)
        envenenados = {}
        for cliente in self.clientes_maliciosos:
            idx = particoes[cliente]
            candidatos = idx[y[idx] == self.origem]
            n = int(round(self.taxa * len(candidatos)))
            escolhidos = rng.choice(candidatos, n, replace=False) if n else candidatos[:0]
            x_env[escolhidos] = self.aplicar_gatilho(x_env[escolhidos])
            y_env[escolhidos] = self.alvo
            envenenados[cliente] = {"exemplos": len(idx), "envenenados": int(n)}
        return x_env, y_env, {"clientes_maliciosos": list(self.clientes_maliciosos),
                              "features_gatilho": self._colunas(x.shape[1]).tolist(),
                              "valor_gatilho": self.valor, "taxa_envenenamento": self.taxa,
                              "envenenados_por_cliente": envenenados}

    def _acertou_alvo(self, scores, limiar):
        previsto_ddos = scores >= limiar
        return previsto_ddos if self.alvo == DDOS else ~previsto_ddos

    def bsr(self, pontuar, xv, yv, limiar=0.5):
        origem = xv[yv == self.origem]
        com_gatilho = self.aplicar_gatilho(origem)
        return {"bsr": float(np.mean(self._acertou_alvo(pontuar(com_gatilho), limiar))),
                "bsr_sem_gatilho": float(np.mean(self._acertou_alvo(pontuar(origem), limiar))),
                "n_bsr": int(len(origem))}


def carregar_ataque(spec, argumentos_json=None):
    kwargs = json.loads(argumentos_json) if argumentos_json else {}
    if spec in (None, "", "nenhum"):
        return AtaqueBackdoor()
    if spec == "referencia":
        return AtaqueReferencia(**kwargs)
    modulo, _, classe = spec.partition(":")
    if not classe:
        raise ValueError("Use 'nenhum', 'referencia' ou 'modulo:Classe'")
    return getattr(importlib.import_module(modulo), classe)(**kwargs)
