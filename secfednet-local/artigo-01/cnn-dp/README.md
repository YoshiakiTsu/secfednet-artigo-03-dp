# DP-SGD (Opacus) · Artigo 03

Integração do Opacus à CNN-1D em Flower sobre as partições de ajuste e validação interna do Artigo 01, preservando as fontes originais intactas.

## Ambiente

Da raiz do repositório:

```bash
uv --no-config venv --python 3.14 secfednet-local/artigo-01/cnn-dp/.venv
uv --no-config pip install --python secfednet-local/artigo-01/cnn-dp/.venv/bin/python --default-index https://pypi.org/simple \
    "flwr==1.32.0" "numpy==2.3.5" torch "opacus>=1.4" scipy pandas matplotlib scikit-learn
```

Em Linux x86-64, sincronize primeiro `secfednet-local/artigo-01/cnn-flower/requirements.lock` e instale `requirements_dp.txt` em seguida.

## Execução

```bash
bash secfednet-local/artigo-01/cnn-dp/reproduzir_dp.sh planejar --rodadas 20
bash secfednet-local/artigo-01/cnn-dp/reproduzir_dp.sh smoke
bash secfednet-local/artigo-01/cnn-dp/reproduzir_dp.sh grade ../resultados/dp-sgd20 --protocolo-base fedavg_sgd_20 --seeds 0 1 2
bash secfednet-local/artigo-01/cnn-dp/reproduzir_dp.sh analise ../resultados/dp-sgd20 --utilidade macro_f1_cal
```

Protocolos suportados em `--protocolo-base`:
- `fedavg_sgd_20`: 20 rodadas, SGD `lr=0.01`, agregação uniforme (`1/5`), pareado com `protocolo_20.json`.
- `fedavg_adam_3`: 3 rodadas, Adam `lr=0.001`, agregação ponderada por exemplos, pareado com `cnn-validacao`.

## Calibração de ruído (RDP, lote 512, $\delta_i = 1/N_i$)

Suportes por cliente no ajuste (`203.251` fluxos): `4.605 / 19.982 / 6.300 / 50.749 / 121.615`.

### 20 rodadas (`fedavg_sgd_20`)

| Cliente | $N_i$ | $q_i$ | Passos | $\varepsilon=0,5$ | $\varepsilon=1$ | $\varepsilon=2$ | $\varepsilon=4$ | $\varepsilon=8$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4.605 | 0,1111 | 180 | 9,27 | 5,09 | 2,87 | 1,73 | 1,12 |
| 1 | 19.982 | 0,0250 | 800 | 4,99 | 2,75 | 1,62 | 1,06 | 0,78 |
| 2 | 6.300 | 0,0769 | 260 | 7,94 | 4,36 | 2,48 | 1,51 | 1,01 |
| 3 | 50.749 | 0,0100 | 2.000 | 3,40 | 1,92 | 1,19 | 0,85 | 0,66 |
| 4 | 121.615 | 0,0042 | 4.760 | 2,38 | 1,40 | 0,95 | 0,73 | 0,59 |

### 3 rodadas (`fedavg_adam_3`)

| Cliente | $N_i$ | $q_i$ | Passos | $\varepsilon=0,5$ | $\varepsilon=1$ | $\varepsilon=2$ | $\varepsilon=4$ | $\varepsilon=8$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4.605 | 0,1111 | 27 | 3,87 | 2,28 | 1,46 | 1,01 | 0,76 |
| 1 | 19.982 | 0,0250 | 120 | 2,17 | 1,38 | 1,01 | 0,77 | 0,61 |
| 2 | 6.300 | 0,0769 | 39 | 3,34 | 2,00 | 1,31 | 0,93 | 0,71 |
| 3 | 50.749 | 0,0100 | 300 | 1,60 | 1,14 | 0,87 | 0,68 | 0,56 |
| 4 | 121.615 | 0,0042 | 714 | 1,39 | 1,02 | 0,80 | 0,62 | 0,51 |

## Saídas

- `resultados.jsonl` e `argumentos.json`: registro por execução com matriz de confusão, falsos negativos DDoS, falsos positivos BENIGN, limiar calibrado em $\text{FPR}\le 1\%$, BSR e contabilidade $(\varepsilon_i, \delta_i, \sigma_i, q_i)$ por cliente.
- `analise/agregado.csv`, `analise/tabela_trilemma.md` e curvas PNG de utilidade, BSR, fronteira de Pareto e fração de exemplos cortados.
