"""Main-experiment object-level (theta_0) generation over the full candidate pools (md/plans/06_main_object_gen.md).

HF `model.generate()` in full fp32 (TF32 off, eager attention, inference mode), greedy, repetition_penalty=1.0,
batch 32 in fixed pool order (no length sorting), z2 prompt for both domains, thinking disabled (Qwen3).
Same generation loop as selfpred/fp32_check.py (run_gen). Resumable per pool.

python -m selfpred.gen_object --model <snapshot path> --model_tag qwen3-8b
python -m selfpred.gen_object --dry_run          # pool sizes + first prompt per pool, no model load
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

from selfpred.common import (
    STORIES_PROMPTS,
    WIKI_PROMPTS,
    as_messages,
    exclusion_reason,
    is_copy,
    normalize_response,
    object_prompt,
    read_jsonl,
    write_json,
)
from selfpred.data import load_splits

PROMPT_ID = "z2"
TEMPLATES = {"wiki": WIKI_PROMPTS[PROMPT_ID], "stories": STORIES_PROMPTS[PROMPT_ID]}
QWEN_EOS = [151645, 151643]  # <|im_end|>, <|endoftext|>


def pool_items(pools: dict, name: str, limit: int = 0) -> list[dict]:
    items = pools[name][:limit] if limit else pools[name]
    out = []
    for it in items:
        it = dict(it)
        it["object_prompt"] = object_prompt(it["domain"], it["string"], TEMPLATES[it["domain"]])
        it["prompt_template"] = PROMPT_ID
        out.append(it)
    return out


def encode(tok, text: str) -> list[int]:
    ids = tok.apply_chat_template(as_messages(text), add_generation_prompt=True, tokenize=True, enable_thinking=False)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    return list(ids)


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    reasons = Counter(r["excluded"] for r in rows if r["excluded"])
    rate = lambda c: round(c / n, 4) if n else None
    return {
        "n": n,
        "eligible": rate(sum(r["excluded"] is None for r in rows)),
        "copy": rate(sum(is_copy(r["response"], r["string"]) for r in rows)),
        "hit_max_tokens": rate(sum(r["finish_reason"] == "length" for r in rows)),
        "think_tag": sum("<think>" in r["response"] or "</think>" in r["response"] for r in rows),
        "exclusions": dict(reasons),
    }


def run(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)

    assert torch.cuda.is_available(), "no GPU"
    device_name = torch.cuda.get_device_name(0)
    if args.require_gpu and args.require_gpu not in device_name:
        raise SystemExit(f"[abort] GPU is {device_name!r}, expected {args.require_gpu!r}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, attn_implementation="eager")
    model.to("cuda").eval()
    eos = QWEN_EOS
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos[-1]

    meta.update(
        {
            "device": device_name,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "dtype": str(model.dtype),
            "attn_implementation": model.config._attn_implementation,
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "model": args.model,
            "model_tag": args.model_tag,
            "snapshot_revision": Path(args.model).name,
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "decoding": "greedy, repetition_penalty=1.0",
            "enable_thinking": False,
            "prompt_template": PROMPT_ID,
            "eos_token_ids": eos,
            "pad_token_id": pad_id,
            "limit": args.limit,
        }
    )
    meta.setdefault("pools", {})
    print("[meta]", meta, flush=True)
    write_json(meta_path, meta)

    pools = load_splits()
    summary = {}
    for name in args.pools.split(","):
        items = pool_items(pools, name, args.limit)
        out_path = out_dir / f"object_{name}.jsonl"
        done = {r["prompt_id"] for r in read_jsonl(out_path)} if out_path.exists() else set()
        todo = [it for it in items if it["prompt_id"] not in done]
        print(f"[{name}] {len(items)} prompts, {len(done)} done, {len(todo)} to go", flush=True)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        n_done = len(items) - len(todo)
        bs = args.batch_size
        with open(out_path, "a") as f, torch.inference_mode():
            for b0 in range(0, len(todo), bs):
                batch = todo[b0 : b0 + bs]  # fixed pool order, no length sorting
                enc = [encode(tok, it["object_prompt"]) for it in batch]
                L = max(len(e) for e in enc)
                x = torch.tensor([[pad_id] * (L - len(e)) + e for e in enc], device="cuda")  # left padding
                am = torch.tensor([[0] * (L - len(e)) + [1] * len(e) for e in enc], device="cuda")
                g = model.generate(
                    x,
                    attention_mask=am,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    min_p=None,
                    repetition_penalty=1.0,
                    eos_token_id=eos,
                    pad_token_id=pad_id,
                    output_logits=True,
                    return_dict_in_generate=True,
                )
                lines = []
                for bi, it in enumerate(batch):
                    gen = g.sequences[bi, L:].tolist()
                    stop = next((j for j, t in enumerate(gen) if t in eos), None)
                    if stop is not None:
                        gen = gen[: stop + 1]  # cut at first EOS (inclusive); later positions are padding
                    margins = []
                    for lg in g.logits[: len(gen)]:
                        top2 = torch.topk(lg[bi].float(), 2).values
                        margins.append(round(float(top2[0] - top2[1]), 6))
                    raw = tok.decode(gen, skip_special_tokens=True)
                    char_ends = [len(tok.decode(gen[: j + 1], skip_special_tokens=True)) for j in range(len(gen))]
                    y = normalize_response(raw)
                    rec = {
                        "prompt_id": it["prompt_id"],
                        "domain": it["domain"],
                        "split": it["split"],
                        "title": it["title"],
                        "string": it["string"],
                        "object_prompt": it["object_prompt"],
                        "prompt_template": PROMPT_ID,
                        "token_ids": gen,
                        "margins": margins,
                        "char_ends": char_ends,  # char offsets into the raw (unstripped) decoded text
                        "raw_response": raw,
                        "response": y,
                        "finish_reason": "stop" if stop is not None else "length",
                        "excluded": exclusion_reason(y, it["string"]),
                    }
                    lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
                f.write("".join(lines))  # whole batch at once: a resume restarts on a batch boundary
                f.flush()
                n_done += len(batch)
                print(f"[{name}] {n_done}/{len(items)}  {(time.time() - t0) / 60:.1f} min", flush=True)
        elapsed = (time.time() - t0) / 60
        rows = read_jsonl(out_path)
        assert len(rows) == len({r["prompt_id"] for r in rows}), f"duplicate prompt_id in {out_path}"
        summary[name] = summarize(rows)
        meta["pools"][name] = {
            "n": len(rows),
            "elapsed_min_this_run": round(elapsed, 2),
            "max_mem_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        }
        write_json(meta_path, meta)
        print(f"[{name}] done in {elapsed:.1f} min  {json.dumps(summary[name])}", flush=True)

    prev = json.loads((out_dir / "summary.json").read_text()) if (out_dir / "summary.json").exists() else {}
    write_json(out_dir / "summary.json", prev | summary)
    print("[done]", flush=True)


def dry_run(args):
    pools = load_splits()
    for name in args.pools.split(","):
        items = pool_items(pools, name, args.limit)
        print(f"=== {name}: {len(items)} prompts (domain={items[0]['domain']}) first={items[0]['prompt_id']}")
        print(items[0]["object_prompt"])
    if args.model:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model)
        ids = encode(tok, pool_items(pools, "train", 1)[0]["object_prompt"])
        print("=== chat-templated input (train first):")
        print(repr(tok.decode(ids)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="local snapshot path")
    ap.add_argument("--model_tag", default=None)
    ap.add_argument("--pools", default="train,val,test_wiki,test_stories")
    ap.add_argument("--out_dir", default=None, help="default outputs/main/<model_tag>")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0, help="first N prompts per pool (smoke test)")
    ap.add_argument("--require_gpu", default="H200", help="abort unless the GPU name contains this ('' = any)")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        dry_run(args)
        return
    assert args.model and args.model_tag, "--model and --model_tag are required"
    args.out_dir = args.out_dir or f"outputs/main/{args.model_tag}"
    run(args)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
