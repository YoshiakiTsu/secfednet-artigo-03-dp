#!/usr/bin/env bash
set -euo pipefail

ETAPA=${1:?Informe a etapa: planejar | smoke | grade | analise}
shift
BASE=secfednet-local/artigo-01
DP="$BASE/cnn-dp"
PYTHON="${PYTHON_DP:-$DP/.venv/bin/python}"
command -v "$PYTHON" >/dev/null || { echo "Ambiente não encontrado em $PYTHON" >&2; exit 1; }
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 FLWR_TELEMETRY_ENABLED=0
export PYTHONPATH="integracao/artigo-01:$BASE/cicids2017-corrigido:$BASE/cnn-flower:$BASE/cnn-flower-entrega:$BASE/cnn-flower-clientes:$BASE/cnn-fedprox:$BASE/cnn-validacao:$DP"

case "$ETAPA" in
  planejar)
    "$PYTHON" -B "$DP/planejar_sigma.py" --tamanhos 4605 19982 6300 50749 121615 "$@" ;;
  smoke)
    "$PYTHON" -B "$DP/testar_sintetico.py" ;;
  grade)
    DESTINO=${1:?Informe a pasta de saída nova}; shift
    test -e "$DESTINO/resultados.jsonl" && [[ " $* " != *" --retomar "* ]] && { echo "Já existe: $DESTINO (use --retomar)" >&2; exit 1; }
    test -f "$BASE/cicids2017-corrigido/CICIDS2017_improved.zip" || { echo "Dataset ausente em $BASE/cicids2017-corrigido/" >&2; exit 1; }
    "$PYTHON" -B "$DP/rodar_grade_dp.py" "$BASE/cicids2017-corrigido" "$BASE/cnn-validacao/particao" "$DESTINO" "$@" ;;
  analise)
    DESTINO=${1:?Informe a pasta com resultados.jsonl}; shift
    "$PYTHON" -B "$DP/analisar_trilemma.py" "$DESTINO" --saida "$DESTINO/analise" "$@" ;;
  *) echo "Etapa desconhecida: $ETAPA" >&2; exit 2 ;;
esac
