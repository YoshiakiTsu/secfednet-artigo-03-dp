"""Agrega resultados da grade DP e gera tabelas e figuras."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LIMITE_CLIP = 1e8


def numero(v):
    if v is None:
        return np.nan
    if isinstance(v, str):
        return {"inf": math.inf, "-inf": -math.inf, "nan": np.nan}.get(v, np.nan)
    return float(v)


def carregar(pastas):
    linhas = []
    for pasta in pastas:
        for texto in Path(pasta, "resultados.jsonl").read_text(encoding="utf-8").splitlines():
            if not texto.strip():
                continue
            r = json.loads(texto)
            priv = r.get("privacidade", {})
            clientes = priv.get("clientes", [])
            fracs = [numero(f) for c in clientes for f in c.get("clip_frac", [])]
            linhas.append({
                "config": r["config"], "tipo": r["tipo"], "ataque": r["ataque"], "seed": r["seed"],
                "clip": numero(r.get("clip")), "eps_alvo": numero(r.get("eps_alvo")),
                "sigma_alvo": numero(r.get("sigma_alvo")),
                "eps_max": numero(priv.get("eps_max", "inf")),
                "sigma_max": max([numero(c["sigma"]) for c in clientes], default=0.0),
                "clip_frac": float(np.mean(fracs)) if fracs else np.nan,
                "macro_f1_05": numero(r.get("macro_f1_05")), "recall_05": numero(r.get("recall_05")),
                "fpr_05": numero(r.get("fpr_05")), "macro_f1_cal": numero(r.get("macro_f1_cal")),
                "recall_cal": numero(r.get("recall_cal")), "fpr_cal": numero(r.get("fpr_cal")),
                "fn_ddos_cal": numero(r.get("fn_ddos_cal")), "fp_benign_cal": numero(r.get("fp_benign_cal")),
                "bsr": numero(r.get("bsr")), "bsr_sem_gatilho": numero(r.get("bsr_sem_gatilho")),
                "tempo_s": numero(r.get("tempo_s"))})
    return pd.DataFrame(linhas)


METRICAS = ["macro_f1_05", "recall_05", "fpr_05", "macro_f1_cal", "recall_cal", "fpr_cal",
            "fn_ddos_cal", "fp_benign_cal", "bsr", "bsr_sem_gatilho", "clip_frac", "eps_max", "sigma_max"]


def agregar(df):
    chaves = ["config", "tipo", "ataque", "clip", "eps_alvo", "sigma_alvo"]
    g = df.groupby(chaves, dropna=False)
    media = g[METRICAS].mean().add_suffix("_media")
    desvio = g[METRICAS].std(ddof=1).add_suffix("_dp")
    n = g.size().rename("n_seeds")
    ag = pd.concat([media, desvio, n], axis=1).reset_index()
    ag["eps_plot"] = ag["eps_alvo"].where(ag["eps_alvo"].notna(), ag["eps_max_media"])
    return ag


def eixo_epsilon(valores):
    finitos = [v for v in valores if np.isfinite(v) and v > 0]
    teto = (max(finitos) * 2.0) if finitos else 1.0
    pos = {v: (teto if not np.isfinite(v) else v) for v in valores}
    return pos, teto


def formatar_eixo(ax, valores, teto):
    ticks = sorted({v for v in valores if np.isfinite(v) and v > 0})
    ax.set_xscale("log")
    ax.set_xticks(ticks + [teto])
    ax.set_xticklabels([f"{t:g}" for t in ticks] + ["∞"])
    ax.minorticks_off()
    ax.set_xlabel("privacy budget ε-alvo por cliente (∞ = sem ruído)")


def linhas_dp(ag, ataque):
    sel = ag[(ag["ataque"] == ataque) & ag["tipo"].isin(["dp_eps", "dp_sig", "clip_so"])
             & (ag["clip"] < LIMITE_CLIP)]
    return sel


def referencia(ag, ataque, config):
    sel = ag[(ag["ataque"] == ataque) & (ag["config"] == config)]
    return sel.iloc[0] if len(sel) else None


def figura_curvas(ag, ataque, metrica, rotulo_y, arquivo, melhor_alto=True):
    sel = linhas_dp(ag, ataque)
    sel = sel.dropna(subset=[f"{metrica}_media"])
    if sel.empty:
        return False
    pos, teto = eixo_epsilon(sel["eps_plot"].tolist())
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for clip, grupo in sel.groupby("clip"):
        grupo = grupo.assign(x=grupo["eps_plot"].map(pos)).sort_values("x")
        ax.errorbar(grupo["x"], grupo[f"{metrica}_media"], yerr=grupo[f"{metrica}_dp"].fillna(0),
                    marker="o", capsize=3, label=f"C = {clip:g}")
    for config, estilo, nome in (("baseline_aluno1", "--", "sem DP"),
                                 ("opacus_neutro", ":", "Opacus σ=0, sem clipping")):
        ref = referencia(ag, ataque, config)
        if ref is not None and not np.isnan(ref[f"{metrica}_media"]):
            ax.axhline(ref[f"{metrica}_media"], color="gray", linestyle=estilo, linewidth=1, label=nome)
    formatar_eixo(ax, sel["eps_plot"].tolist(), teto)
    ax.set_ylabel(rotulo_y)
    ax.set_title(f"{rotulo_y} x ε (ataque: {ataque}); {'maior' if melhor_alto else 'menor'} é melhor")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(arquivo, dpi=150)
    plt.close(fig)
    return True


def nao_dominados(pontos):
    indices = []
    for i, (u, b) in enumerate(pontos):
        dominado = any(u2 >= u and b2 <= b and (u2 > u or b2 < b)
                       for j, (u2, b2) in enumerate(pontos) if j != i)
        if not dominado:
            indices.append(i)
    return indices


def figura_pareto(ag, ataque, metrica, rotulo_x, arquivo):
    sel = ag[(ag["ataque"] == ataque) & ag["tipo"].isin(["dp_eps", "dp_sig", "clip_so", "opacus_neutro",
                                                         "baseline_aluno1"])]
    sel = sel.dropna(subset=[f"{metrica}_media", "bsr_media"])
    if sel.empty:
        return False
    pos, teto = eixo_epsilon(sel["eps_plot"].tolist())
    fig, ax = plt.subplots(figsize=(7, 5))
    cores = plt.get_cmap("viridis")
    logs = {v: math.log10(pos[v]) for v in pos}
    lo, hi = min(logs.values()), max(logs.values())
    clips = sorted(c for c in sel["clip"].dropna().unique() if c < LIMITE_CLIP)
    marcadores = dict(zip(clips, "osD^v<>p"))
    for _, r in sel.iterrows():
        cor = cores((logs[r["eps_plot"]] - lo) / (hi - lo + 1e-12))
        ax.scatter(r[f"{metrica}_media"], r["bsr_media"], color=cor, edgecolor="k",
                   marker=marcadores.get(r["clip"], "*"), s=70 if r["clip"] in marcadores else 130)
    pontos = list(zip(sel[f"{metrica}_media"], sel["bsr_media"]))
    frente = sorted(nao_dominados(pontos), key=lambda i: pontos[i][0])
    ax.plot([pontos[i][0] for i in frente], [pontos[i][1] for i in frente], "k-", alpha=0.5,
            label="fronteira de Pareto")
    for c, m in marcadores.items():
        ax.scatter([], [], marker=m, color="w", edgecolor="k", label=f"C = {c:g}")
    ax.scatter([], [], marker="*", color="w", edgecolor="k", s=130, label="sem clipping / sem DP")
    sm = plt.cm.ScalarMappable(cmap=cores, norm=plt.Normalize(lo, hi))
    barra = fig.colorbar(sm, ax=ax)
    ticks = sorted({v for v in pos if np.isfinite(v)}) + ([math.inf] if any(not np.isfinite(v) for v in pos) else [])
    barra.set_ticks([logs[t] for t in ticks])
    barra.set_ticklabels([f"{t:g}" if np.isfinite(t) else "∞" for t in ticks])
    barra.set_label("ε")
    ax.set_xlabel(rotulo_x)
    ax.set_ylabel("BSR (menor é melhor)")
    ax.set_title(f"Utilidade x segurança (ataque: {ataque})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(arquivo, dpi=150)
    plt.close(fig)
    return True


def tabela_markdown(ag, caminho):
    colunas = [("config", "config"), ("n_seeds", "seeds"), ("eps_max_media", "ε máx"),
               ("sigma_max_media", "σ máx"), ("macro_f1_05_media", "macro-F1@0,5"),
               ("macro_f1_cal_media", "macro-F1@FPR≤1%"),
               ("recall_cal_media", "recall@FPR≤1%"), ("fn_ddos_cal_media", "FN DDoS@cal"),
               ("fpr_05_media", "FPR@0,5"), ("bsr_media", "BSR"),
               ("clip_frac_media", "% cortados")]
    linhas = ["| " + " | ".join(n for _, n in colunas) + " | ataque |",
              "|" + "---|" * (len(colunas) + 1)]
    for _, r in ag.sort_values(["ataque", "tipo", "eps_alvo", "clip"]).iterrows():
        celulas = []
        for chave, _ in colunas:
            v = r[chave]
            if chave in ("config",):
                celulas.append(str(v))
            elif chave == "n_seeds":
                celulas.append(str(int(v)))
            elif isinstance(v, float) and np.isnan(v):
                celulas.append("—")
            elif isinstance(v, float) and np.isinf(v):
                celulas.append("∞")
            elif chave == "clip_frac_media":
                celulas.append(f"{100 * v:.1f}")
            elif chave == "fn_ddos_cal_media":
                celulas.append(f"{v:.1f}")
            else:
                dp = r.get(chave.replace("_media", "_dp"), np.nan)
                texto = f"{v:.4f}" if chave not in ("eps_max_media", "sigma_max_media") else f"{v:.3g}"
                celulas.append(texto + (f" ± {dp:.4f}" if isinstance(dp, float) and not np.isnan(dp)
                                        and chave.startswith(("macro", "recall", "bsr", "fpr")) else ""))
        linhas.append("| " + " | ".join(celulas) + f" | {r['ataque']} |")
    Path(caminho).write_text("\n".join(linhas) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pastas", nargs="+", type=Path)
    p.add_argument("--saida", type=Path, required=True)
    p.add_argument("--utilidade", choices=("macro_f1_05", "recall_cal", "macro_f1_cal"),
                   default="macro_f1_05")
    args = p.parse_args()
    df = carregar(args.pastas)
    args.saida.mkdir(parents=True, exist_ok=True)
    ag = agregar(df)
    ag.to_csv(args.saida / "agregado.csv", index=False)
    tabela_markdown(ag, args.saida / "tabela_trilemma.md")
    nomes = {"macro_f1_05": "macro-F1 (limiar 0,5)", "recall_cal": "recall DDoS @ FPR≤1%",
             "macro_f1_cal": "macro-F1 (limiar calibrado)"}
    gerados = []
    for ataque in sorted(ag["ataque"].unique()):
        for metrica in (args.utilidade, "recall_cal") if args.utilidade != "recall_cal" else ("recall_cal",):
            arq = args.saida / f"utilidade_{metrica}_{ataque}.png"
            if figura_curvas(ag, ataque, metrica, nomes[metrica], arq):
                gerados.append(arq.name)
        arq = args.saida / f"bsr_{ataque}.png"
        if figura_curvas(ag, ataque, "bsr", "BSR", arq, melhor_alto=False):
            gerados.append(arq.name)
        arq = args.saida / f"pareto_{args.utilidade}_{ataque}.png"
        if figura_pareto(ag, ataque, args.utilidade, nomes[args.utilidade], arq):
            gerados.append(arq.name)
        arq = args.saida / f"clipping_{ataque}.png"
        if figura_curvas(ag, ataque, "clip_frac", "fração de exemplos cortados", arq, melhor_alto=False):
            gerados.append(arq.name)
    print(f"{len(df)} execuções, {len(ag)} configurações. Saídas em {args.saida}:")
    for nome in ["agregado.csv", "tabela_trilemma.md"] + gerados:
        print(" -", nome)


if __name__ == "__main__":
    main()
