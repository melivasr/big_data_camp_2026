#!/usr/bin/env bash
# Pipeline completo en la A100. Correr dentro de tmux, con el entorno conda activado:
#   conda activate t2cq && bash text-to-cad/scripts/run_a100.sh
# Prueba de humo (minutos): SMOKE=1 bash text-to-cad/scripts/run_a100.sh
set -euo pipefail
# No usar PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True: la vGPU (GRID A100D) no soporta la memoria
# virtual de CUDA y falla con "CUDA driver error: operation not supported".
export USE_HUB_KERNELS=NO  # sin descargas de kernels del Hub (falla con 429 sin token)
cd "$(dirname "$0")/../src"

MODEL=${MODEL:-Qwen/Qwen3-1.7B}
if [[ "${SMOKE:-0}" == "1" ]]; then
  N_TRAIN=${N_TRAIN:-40}; N_VAL=${N_VAL:-10}; N_TEST=${N_TEST:-10}; EPOCHS=${EPOCHS:-1}
else
  N_TRAIN=${N_TRAIN:-3500}; N_VAL=${N_VAL:-750}; N_TEST=${N_TEST:-750}; EPOCHS=${EPOCHS:-3}
fi
RUN_ID=${RUN_ID:-$(date +%Y%m%d-%H%M)$([[ "${SMOKE:-0}" == "1" ]] && echo -smoke)}
mkdir -p ../results
# La IoU se calcula solo en test (val sirve para la pérdida de validación del ajuste). Se borran
# las salidas de val de corridas anteriores para que no se archiven en esta.
rm -f ../results/metrics_val.csv ../results/resumen_val.md ../outputs/gen/val_*.jsonl
DUR=../results/duraciones.md
DURCSV=../results/duraciones.csv
echo "corrida,paso,segundos" > "$DURCSV"
{
  echo "# Duraciones en la A100 ($(date '+%Y-%m-%d %H:%M'))"
  echo
  echo "Modelo: $MODEL · train/val/test: $N_TRAIN/$N_VAL/$N_TEST · épocas: $EPOCHS · GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  echo
  echo "| Paso | Duración |"
  echo "|---|---|"
} > "$DUR"

paso() {  # paso "nombre" comando...
  local nombre=$1; shift
  echo "==> $nombre"
  local t0=$(date +%s)
  "$@"
  local s=$(( $(date +%s) - t0 ))
  printf '| %s | %d min %02d s |\n' "$nombre" $((s / 60)) $((s % 60)) >> "$DUR"
  printf '%s,"%s",%d\n' "$RUN_ID" "$nombre" "$s" >> "$DURCSV"
}

paso "1. Preprocesamiento" python preprocessing.py --model "$MODEL" --out ../data \
  --n_train "$N_TRAIN" --n_val "$N_VAL" --n_test "$N_TEST"
paso "2. STL de referencia (test)" python make_gt_stl.py --split test
paso "3. Generación test, original" python generate.py --model "$MODEL" --split test --tag base \
  --batch_size "${GEN_BATCH:-16}" --repetition_penalty "${REP_PENALTY:-1.05}"
paso "4. Ajuste LoRA" python train_lora.py --model "$MODEL" --epochs "$EPOCHS" \
  --lr "${LR:-2e-4}" --batch_size "${BATCH:-4}" --grad_accum "${ACCUM:-4}" --rank "${RANK:-16}"
paso "5. Generación test, LoRA" python generate.py --model "$MODEL" --split test --tag lora --adapter ../outputs/lora \
  --batch_size "${GEN_BATCH:-16}" --repetition_penalty "${REP_PENALTY:-1.05}"
paso "6. Evaluación test (pareada)" python evaluate.py --split test --tags base lora
paso "7. Figuras" python figures.py

echo >> "$DUR"
echo "Estimación previa para el ajuste (tabla_modelos_vs_muestras.md, 1.7B): ~12 min con 5000 muestras y 2 épocas." >> "$DUR"
cat "$DUR"

# Archivar la corrida y regenerar los CSV de auditoría de todas las corridas
printf '{"corrida": "%s", "modelo": "%s", "n_train": %s, "n_val": %s, "n_test": %s, "epocas": %s, "commit": "%s"}\n' \
  "$RUN_ID" "$MODEL" "$N_TRAIN" "$N_VAL" "$N_TEST" "$EPOCHS" "$(git rev-parse --short HEAD)" > ../results/run.json
mkdir -p "../results/runs/$RUN_ID"
cp ../results/*.json ../results/*.csv ../results/*.md ../results/*.pdf ../results/*.png "../results/runs/$RUN_ID/" 2>/dev/null || true
cp ../outputs/gen/*.jsonl "../results/runs/$RUN_ID/" 2>/dev/null || true
python export_audit.py
