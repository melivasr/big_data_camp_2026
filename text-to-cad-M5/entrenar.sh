#!/usr/bin/env bash
# Fine-tuning LoRA de Qwen3-1.7B con MLX en una Mac con Apple Silicon (probado en M5, 16 GB).
# Correr desde text-to-cad-M5/, con data/{train,valid,test}.jsonl ya preparados (preparar_datos.py).
#
#   bash entrenar.sh            # entrena (~45 min) y fusiona el adaptador en modelos/qwen3-1.7b-cad
#
# --grad-checkpoint es obligatorio con 16 GB: sin él, batch 4 x 1024 tokens se queda sin memoria
# (pico medido: 10,7 GB con él).
set -euo pipefail

MODELO="${MODELO:-Qwen/Qwen3-1.7B}"
ADAPTADOR="${ADAPTADOR:-adapters/qwen3-1.7b-cad}"
FUSIONADO="${FUSIONADO:-modelos/qwen3-1.7b-cad}"
ITERS="${ITERS:-600}"

mkdir -p "$ADAPTADOR"
mlx_lm.lora \
  --model "$MODELO" \
  --train \
  --data ./data \
  --iters "$ITERS" \
  --batch-size 4 \
  --mask-prompt \
  --max-seq-length 1024 \
  --grad-checkpoint \
  --steps-per-report 20 \
  --steps-per-eval 100 \
  --val-batches 25 \
  --save-every 100 \
  --adapter-path "$ADAPTADOR" \
  --seed 0 2>&1 | tee "$ADAPTADOR/entrenamiento.log"

# Fusiona el adaptador con el modelo base, en formato Hugging Face, para evaluarlo con transformers
mlx_lm.fuse --model "$MODELO" --adapter-path "$ADAPTADOR" --save-path "$FUSIONADO"
echo "Modelo ajustado en $FUSIONADO"
