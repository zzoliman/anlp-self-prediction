"""LoRA SFT on self-prediction examples (Section 2.3 / 3).

Loss is applied only to the property-answer tokens (+ the end-of-turn token so the model stops).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from torch.utils.data import Dataset

from selfpred.common import Timer, read_jsonl, write_json

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class SFTDataset(Dataset):
    def __init__(self, rows, tok, max_len: int, template_kwargs: dict | None = None):
        self.items = []
        n_trunc = 0
        for r in rows:
            p_ids = tok.apply_chat_template(r["messages"], add_generation_prompt=True, tokenize=True, **(template_kwargs or {}))
            if isinstance(p_ids, dict) or hasattr(p_ids, "input_ids"):  # transformers 5.x may return a BatchEncoding
                p_ids = p_ids["input_ids"]
            a_ids = tok(r["answer"] + tok.eos_token, add_special_tokens=False)["input_ids"]
            ids = list(p_ids) + a_ids
            labels = [-100] * len(p_ids) + a_ids
            if len(ids) > max_len:  # keep the answer, drop the left of the prompt
                n_trunc += 1
                ids, labels = ids[-max_len:], labels[-max_len:]
            self.items.append((ids, labels))
        if n_trunc:
            print(f"[train] truncated {n_trunc} examples to {max_len} tokens", flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ids, labels = self.items[i]
        return {"input_ids": ids, "labels": labels}


class PadCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        L = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), L), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), L), -100, dtype=torch.long)
        attn = torch.zeros((len(batch), L), dtype=torch.long)
        for i, b in enumerate(batch):  # right padding
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            labels[i, :n] = torch.tensor(b["labels"])
            attn[i, :n] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": attn}


def _report_to(choice: str) -> list[str]:
    if choice != "auto":
        return [] if choice == "none" else [choice]
    netrc = Path.home() / ".netrc"
    logged_in = bool(os.environ.get("WANDB_API_KEY")) or (netrc.exists() and "api.wandb.ai" in netrc.read_text())
    try:
        import wandb  # noqa: F401
    except (ImportError, AttributeError):  # AttributeError: broken wandb install
        logged_in = False
    return ["wandb"] if logged_in else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="dir with train.jsonl / val.jsonl")
    ap.add_argument("--out_dir", default=None, help="adapter -> <out_dir>/adapter, train_info.json (default: data_dir)")
    ap.add_argument("--no_think", action="store_true", help="chat template enable_thinking=False (Qwen3)")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch_size", type=int, default=16, help="per-device batch size")
    ap.add_argument("--grad_accum", type=int, default=1, help="effective batch = batch_size * grad_accum")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=-1, help="for smoke tests")
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=64)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--report_to", default="auto", help="auto | wandb | none")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

    set_seed(args.seed)
    data = Path(args.data_dir)
    out = Path(args.out_dir or args.data_dir)
    out.mkdir(parents=True, exist_ok=True)
    adapter_dir = out / "adapter"
    tkw = {"enable_thinking": False} if args.no_think else {}

    with Timer(out, "train/total"):
        tok = AutoTokenizer.from_pretrained(args.model)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        train_ds = SFTDataset(read_jsonl(data / "train.jsonl"), tok, args.max_len, tkw)
        val_ds = SFTDataset(read_jsonl(data / "val.jsonl"), tok, args.max_len, tkw)
        print(f"[train] train={len(train_ds)} val={len(val_ds)}", flush=True)
        ex_ids, ex_labels = train_ds.items[0]
        print("[train] example input:\n" + tok.decode(ex_ids), flush=True)
        print("[train] supervised tokens: " + repr(tok.decode([t for t in ex_labels if t != -100])), flush=True)

        import transformers
        from packaging.version import Version

        dtype_kw = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
        model = AutoModelForCausalLM.from_pretrained(args.model, attn_implementation="sdpa", **{dtype_kw: torch.bfloat16})
        lcfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=LORA_TARGETS,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lcfg)
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())
        print(f"[train] trainable params: {n_trainable:,} / {n_total:,} ({100 * n_trainable / n_total:.3f}%)", flush=True)

        targs = TrainingArguments(
            output_dir=str(out / "trainer_tmp"),
            run_name=args.run_name,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size * 2,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            lr_scheduler_type="linear",
            warmup_steps=0,
            optim="adamw_torch",
            weight_decay=0.0,
            bf16=True,
            logging_steps=10,
            save_strategy="no",
            eval_strategy="no",
            report_to=_report_to(args.report_to),
            remove_unused_columns=False,
            gradient_checkpointing=args.grad_ckpt,
            dataloader_num_workers=2,
            seed=args.seed,
        )
        trainer = Trainer(
            model=model,
            args=targs,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=PadCollator(tok.pad_token_id),
        )
        tr = trainer.train()
        ev = trainer.evaluate()  # val loss on pre-SFT val examples, once at the end
        print(f"[train] train_loss={tr.training_loss:.4f} val_loss={ev.get('eval_loss'):.4f}", flush=True)

        model.save_pretrained(adapter_dir)
        tok.save_pretrained(adapter_dir)

    write_json(
        out / "train_info.json",
        {
            "model": args.model,
            "n_train_examples": len(train_ds),
            "n_val_examples": len(val_ds),
            "trainable_params": n_trainable,
            "total_params": n_total,
            "trainable_pct": round(100 * n_trainable / n_total, 4),
            "train_loss": tr.training_loss,
            "val_loss": ev.get("eval_loss"),
            "global_steps": tr.global_step,
            "train_runtime_s": tr.metrics.get("train_runtime"),
            "data_dir": str(data),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "max_mem_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
            "hparams": {k: v for k, v in vars(args).items() if k not in ("data_dir", "out_dir")},
        },
    )
    print(f"[train] adapter saved to {adapter_dir}", flush=True)


if __name__ == "__main__":
    main()
