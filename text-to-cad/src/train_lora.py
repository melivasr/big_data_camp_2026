"""
Paso 4: ajuste fino con LoRA de Qwen3-1.7B sobre data/train.jsonl, validando en data/validation.jsonl.

La pérdida se calcula solo sobre los tokens de la respuesta (el código): todo lo anterior al turno del
assistant lleva etiqueta -100. Se evalúa en val varias veces por época para dibujar la curva de entropía
cruzada contra épocas, y se guarda el mejor adaptador según eval_loss.

  python train_lora.py --epochs 3
"""

import argparse
import os

# transformers 5 descarga kernels del Hub al entrenar; sin token falla con 429. Se usan los de PyTorch.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
import json
import math
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from common import DATA, OUTPUTS, RESULTS, load_split, prompt_messages

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode(row: dict, tok, max_len: int) -> dict:
    prompt = tok.apply_chat_template(
        prompt_messages(row),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full = tok.apply_chat_template(
        row["messages"], tokenize=False, enable_thinking=False
    )
    if not full.startswith(
        prompt
    ):  # la plantilla de Qwen3 debería dar el mismo prefijo
        raise ValueError(f"prefijo distinto en {row['uid']}")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    ids = tok(full, add_special_tokens=False)["input_ids"][:max_len]
    labels = [-100] * min(len(p_ids), len(ids)) + ids[len(p_ids) :]
    return {"input_ids": ids, "labels": labels}


def make_collator(pad_id: int):
    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id)
        lab = torch.full((len(batch), n), -100)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            lab[i, :k] = torch.tensor(b["labels"])
            att[i, :k] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    return collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--data_dir", default=str(DATA))
    ap.add_argument("--out", default=str(OUTPUTS / "lora"))
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--evals_per_epoch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.model)
    train = [encode(r, tok, args.max_len) for r in load_split("train", args.data_dir)]
    val = [encode(r, tok, args.max_len) for r in load_split("val", args.data_dir)]
    print(f"train {len(train)}  val {len(val)}")

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    # Los logits de 151 936 tokens dominan la memoria: checkpointing sin reentrada (lo que
    # recomienda PEFT) y enable_input_require_grads para que el gradiente llegue a LoRA.
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.rank,
            lora_alpha=2 * args.rank,
            lora_dropout=0.05,
            target_modules=TARGETS,
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    steps_per_epoch = math.ceil(len(train) / (args.batch_size * args.grad_accum))
    eval_steps = max(1, steps_per_epoch // args.evals_per_epoch)
    targs = TrainingArguments(
        output_dir=str(OUTPUTS / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,  # en transformers 5 un valor < 1 es la fracción de pasos
        max_grad_norm=1.0,
        bf16=True,
        logging_steps=1,  # cada iteración queda en log_history para auditarla
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train,
        eval_dataset=val,
        data_collator=make_collator(tok.pad_token_id),
    )
    t0 = time.time()
    trainer.train()
    secs = time.time() - t0

    trainer.save_model(args.out)  # el mejor checkpoint, ya cargado
    tok.save_pretrained(args.out)
    RESULTS.mkdir(parents=True, exist_ok=True)
    log = {
        "train_seconds": secs,
        "n_train": len(train),
        "n_val": len(val),
        "steps_per_epoch": steps_per_epoch,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval_loss": trainer.state.best_metric,
        "args": vars(args),
        "log_history": trainer.state.log_history,
    }
    (RESULTS / "train_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(
        f"entrenamiento: {secs / 60:.1f} min  mejor eval_loss {trainer.state.best_metric:.4f}"
    )


if __name__ == "__main__":
    main()
