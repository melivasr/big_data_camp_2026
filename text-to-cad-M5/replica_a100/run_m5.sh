#!/usr/bin/env bash
# Réplica en la Mac M5 de text-to-cad/scripts/run_a100.sh (corrida 20261210-it2, commit 51ae78b), con
# el tamaño de train como parámetro y una fase final que guarda los pesos de cada corrida.
#   bash run_m5.sh                    # 400 ejemplos (la réplica original)
#   N_TRAIN=3500 bash run_m5.sh       # más datos; val y test siguen siendo las mismas 50 piezas
# Con la misma semilla, los primeros N de cada split son siempre los mismos: el test es comparable.
set -euo pipefail
cd "$(dirname "$0")"
R=$(pwd)
PY=/Users/dynav/BigData_CENAT/.venv/bin/python
MODEL=Qwen/Qwen3-1.7B
N_TRAIN=${N_TRAIN:-400}; N_VAL=50; N_TEST=50; EPOCHS=2
BATCH=2; ACCUM=8
RUN_ID=${RUN_ID:-m5-it2-n${N_TRAIN}}
GUARDAR="$R/modelos/$RUN_ID"
[[ -e "$GUARDAR" ]] && { echo "Ya existe $GUARDAR: usa otro RUN_ID"; exit 1; }

# Calendario igual al Trainer de HF: pasos = ceil(N/16) por época, 5 % de calentamiento,
# 4 evaluaciones por época. En MLX cada iteración es un microlote de BATCH ejemplos.
STEPS_EPOCH=$(( (N_TRAIN + BATCH * ACCUM - 1) / (BATCH * ACCUM) ))
STEPS=$(( STEPS_EPOCH * EPOCHS ))
WARMUP=$(( (STEPS * 5 + 99) / 100 ))
ITERS=$(( STEPS * ACCUM ))
EVAL_ITERS=$(( (STEPS_EPOCH / 4) * ACCUM ))
sed -e "s/^iters: .*/iters: $ITERS/" \
    -e "s/^  arguments: .*/  arguments: [2.0e-4, $(( STEPS - WARMUP ))]/" \
    -e "s/^  warmup: .*/  warmup: $WARMUP/" \
    -e "s/^steps_per_eval: .*/steps_per_eval: $EVAL_ITERS/" \
    -e "s/^save_every: .*/save_every: $EVAL_ITERS/" \
    -e "s|^adapter_path: .*|adapter_path: adapters/$RUN_ID|" lora_m5.yaml > "lora_$RUN_ID.yaml"
echo "train $N_TRAIN · $STEPS pasos ($ITERS iteraciones) · calentamiento $WARMUP · evaluación cada $EVAL_ITERS iteraciones"

rm -rf results outputs/gen; mkdir -p results outputs
DUR=$R/results/duraciones.md; DURCSV=$R/results/duraciones.csv
echo "corrida,paso,segundos" > "$DURCSV"
{ echo "# Duraciones en la Mac M5 ($(date '+%Y-%m-%d %H:%M'))"; echo
  echo "Modelo: $MODEL · train/val/test: $N_TRAIN/$N_VAL/$N_TEST · épocas: $EPOCHS · $(sysctl -n machdep.cpu.brand_string), $(( $(sysctl -n hw.memsize) / 1073741824 )) GB"; echo
  echo "| Paso | Duración |"; echo "|---|---|"; } > "$DUR"
paso() { local nombre=$1; shift; echo "==> $nombre"; local t0=$(date +%s); "$@"; local s=$(( $(date +%s) - t0 ))
  printf '| %s | %d min %02d s |\n' "$nombre" $((s / 60)) $((s % 60)) >> "$DUR"; printf '%s,"%s",%d\n' "$RUN_ID" "$nombre" "$s" >> "$DURCSV"; }

cd src
paso "1. Preprocesamiento" $PY preprocessing.py --model "$MODEL" --out ../data --n_train "$N_TRAIN" --n_val $N_VAL --n_test $N_TEST
paso "2. STL de referencia (test)" $PY make_gt_stl.py --split test
paso "3. Generación test, original" $PY generate_m5.py --model "$MODEL" --split test --tag base
cd ..
T0=$(date +%s)
paso "4. Ajuste LoRA (MLX)" bash -o pipefail -c "$PY -m mlx_lm lora --config lora_$RUN_ID.yaml 2>&1 | tee results/train_mlx.log"
TRAIN_S=$(( $(date +%s) - T0 ))
# Mejor checkpoint por pérdida de validación, como load_best_model_at_end
BEST=$($PY src/mlx_a_train_log.py results/train_mlx.log results/train_log.json "$TRAIN_S" "$N_TRAIN" "$STEPS_EPOCH" | tee /dev/stderr | sed -E 's/.*iteración ([0-9]+).*/\1/')
AD="adapters/$RUN_ID"
CK="$AD/$(printf '%07d' "$BEST")_adapters.safetensors"
[[ -f "$CK" ]] && cp "$CK" "$AD/adapters.safetensors"  # si es la última iteración, ya es adapters.safetensors
paso "4b. Fusión del adaptador" $PY -m mlx_lm fuse --model "$MODEL" --adapter-path "$AD" --save-path outputs/lora_fusionado
cd src
paso "5. Generación test, LoRA" $PY generate_m5.py --model ../outputs/lora_fusionado --split test --tag lora
paso "6. Evaluación test (pareada)" $PY evaluate.py --split test --tags base lora
paso "7. Figuras" $PY figures.py
cd ..

# 8. Guardar los pesos de esta corrida: el adaptador LoRA (~70 MB) y el modelo fusionado (~3,4 GB),
# con la configuración, el log y los resultados. Los checkpoints intermedios se borran.
guardar() {
  mkdir -p "$GUARDAR/adaptador" "$GUARDAR/resultados"
  cp "$AD/adapters.safetensors" "$AD/adapter_config.json" "$GUARDAR/adaptador/"
  mv outputs/lora_fusionado "$GUARDAR/fusionado"
  cp "lora_$RUN_ID.yaml" "$GUARDAR/lora_m5.yaml"
  cp results/* outputs/gen/test_*.jsonl "$GUARDAR/resultados/"
  printf '{"corrida": "%s", "n_train": %s, "n_val": %s, "n_test": %s, "epocas": %s, "pasos": %s, "mejor_iteracion": %s}\n' \
    "$RUN_ID" "$N_TRAIN" "$N_VAL" "$N_TEST" "$EPOCHS" "$STEPS" "$BEST" > "$GUARDAR/run.json"
  rm -rf "$AD"
}
paso "8. Guardar pesos" guardar
cp "$DUR" "$GUARDAR/resultados/"
du -sh "$GUARDAR"/*
cat "$DUR"
