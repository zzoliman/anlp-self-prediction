"""fp32 reproducibility check for object-level (theta_0) generation.

--mode gen     : HF greedy generation in full fp32 (TF32 off, eager attention, batch 1, no padding)
                 for the theta_0 train prompts of the base run. Saves token ids, text and the
                 per-step top1-top2 logit margin. Resumable (skips prompt_ids already written).
--mode compare : pairwise disagreement between fp32 runs (e.g. A40 vs L40) and the bf16 vLLM runs.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import time
from pathlib import Path

from selfpred.common import as_messages, exclusion_reason, normalize_response, read_jsonl, words, write_json

BF16_RUNS = {
    "bf16_A40(mixed)": "outputs/qwen2.5-7b/word/mixed/object_train_theta0.jsonl",
    "bf16_L40(prefix_free)": "outputs/qwen2.5-7b/word/prefix_free/object_train_theta0.jsonl",
}
MAX_K = 13  # largest target position k = n + h (n<=8, h<=5)


def run_gen(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Full fp32: no TF32 in matmuls / convolutions
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32, attn_implementation="eager")
    model.to(dev).eval()
    eos = [151645, 151643] if "qwen" in args.model.lower() else [tok.eos_token_id]

    rows = read_jsonl(args.prompts)
    if args.limit:
        rows = rows[: args.limit]
    out_path = Path(args.out_dir) / "object_train_theta0_fp32.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["prompt_id"] for r in read_jsonl(out_path)} if out_path.exists() else set()

    meta = {
        "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
        "torch": torch.__version__,
        "dtype": str(model.dtype),
        "attn_implementation": model.config._attn_implementation,
        "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "model": args.model,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
    }
    print("[meta]", meta, flush=True)
    write_json(Path(args.out_dir) / "meta.json", meta)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos[-1]
    todo = [r for r in rows if r["prompt_id"] not in done]
    bs = args.batch_size
    t0 = time.time()
    n_done = len(rows) - len(todo)
    with open(out_path, "a") as f, torch.inference_mode():
        for b0 in range(0, len(todo), bs):
            batch = todo[b0 : b0 + bs]  # original pool order, no length sorting
            enc = []
            for r in batch:
                ids = tok.apply_chat_template(as_messages(r["object_prompt"]), add_generation_prompt=True, tokenize=True)
                if isinstance(ids, dict) or hasattr(ids, "input_ids"):
                    ids = ids["input_ids"]
                enc.append(list(ids))
            L = max(len(e) for e in enc)
            # left padding (bs=1 -> no padding at all)
            x = torch.tensor([[pad_id] * (L - len(e)) + e for e in enc], device=dev)
            am = torch.tensor([[0] * (L - len(e)) + [1] * len(e) for e in enc], device=dev)
            g = model.generate(
                x,
                attention_mask=am,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                eos_token_id=eos,
                pad_token_id=pad_id,
                output_logits=True,
                return_dict_in_generate=True,
            )
            for bi, r in enumerate(batch):
                gen = g.sequences[bi, L:].tolist()
                # finished rows are filled with pad after EOS: cut at the first EOS (inclusive)
                stop = next((j for j, t in enumerate(gen) if t in eos), None)
                if stop is not None:
                    gen = gen[: stop + 1]
                margins = []
                for lg in g.logits[: len(gen)]:  # raw fp32 logits, one per generated step
                    top2 = torch.topk(lg[bi].float(), 2).values
                    margins.append(round(float(top2[0] - top2[1]), 6))
                finish = "stop" if stop is not None else "length"
                text = tok.decode(gen, skip_special_tokens=True)
                # character end of the decoded text after each token (exact token -> word mapping later)
                char_ends = [len(tok.decode(gen[: j + 1], skip_special_tokens=True)) for j in range(len(gen))]
                f.write(
                    json.dumps(
                        {
                            "prompt_id": r["prompt_id"],
                            "object_prompt": r["object_prompt"],
                            "string": r.get("string"),
                            "token_ids": gen,
                            "margins": margins,
                            "char_ends": char_ends,
                            "response": text,
                            "finish_reason": finish,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            f.flush()
            n_done += len(batch)
            print(f"[gen] {n_done}/{len(rows)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    elapsed = (time.time() - t0) / 60
    meta["elapsed_min"] = round(elapsed, 2)
    if dev == "cuda":
        meta["max_mem_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    write_json(Path(args.out_dir) / "meta.json", meta)
    print(f"[gen] done in {elapsed:.1f} min", flush=True)


def _first_div(a: list, b: list) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def _pair(name_a, A, name_b, B):
    keys = [k for k in A if k in B]
    text_diff = word_diff = early = flips = 0
    pos = []
    for k in keys:
        ya, yb = normalize_response(A[k]["response"]), normalize_response(B[k]["response"])
        if ya != yb:
            text_diff += 1
        d = _first_div(words(ya), words(yb))
        if d is not None:
            word_diff += 1
            pos.append(d)
            if d < MAX_K:
                early += 1
        s = A[k].get("string")
        if (exclusion_reason(ya, s) is None) != (exclusion_reason(yb, s) is None):
            flips += 1
    n = len(keys)
    return {
        "a": name_a,
        "b": name_b,
        "common": n,
        "text_diff": text_diff,
        "text_diff_rate": round(text_diff / n, 4) if n else None,
        "word_seq_diff": word_diff,
        f"diverge_within_first_{MAX_K}_words": early,
        f"diverge_within_first_{MAX_K}_words_rate": round(early / n, 4) if n else None,
        "median_first_diverge_word_idx": st.median(pos) if pos else None,
        "eligibility_flips": flips,
    }


def run_compare(args):
    runs = {name: {r["object_prompt"]: r for r in read_jsonl(p)} for name, p in BF16_RUNS.items()}
    fp32 = {}
    for spec in args.fp32_runs:
        name, path = spec.split("=", 1)
        fp32[name] = {r["object_prompt"]: r for r in read_jsonl(path)}
    runs.update(fp32)

    names = list(runs)
    pairs = [_pair(a, runs[a], b, runs[b]) for i, a in enumerate(names) for b in names[i + 1 :]]
    for p in pairs:
        print(json.dumps(p), flush=True)

    # fp32-vs-fp32: margin at the first differing token
    margin_report = {}
    fnames = list(fp32)
    for i, a in enumerate(fnames):
        for b in fnames[i + 1 :]:
            ms = []
            for k, ra in fp32[a].items():
                rb = fp32[b].get(k)
                if rb is None:
                    continue
                d = _first_div(ra["token_ids"], rb["token_ids"])
                if d is not None and d < len(ra["margins"]) and d < len(rb["margins"]):
                    ms.append((ra["margins"][d], rb["margins"][d]))
            margin_report[f"{a}|{b}"] = {"n_token_diverged": len(ms), "margins_at_divergence": ms[:50]}

    # How many fp32 labels sit on a near-tie: min margin over tokens up to the end of word MAX_K
    tie_report = {}
    for name, R in fp32.items():
        mins = []
        for r in R.values():
            mins.append(min(r["margins"][: max(1, _tokens_through_word(r, MAX_K))] or [float("inf")]))
        tie_report[name] = {
            f"min_margin<{t}": sum(m < t for m in mins) for t in (1e-4, 1e-3, 1e-2, 5e-2, 1e-1, 5e-1)
        } | {"n": len(mins)}

    out = Path(args.out_dir) / "compare.json"
    write_json(out, {"pairs": pairs, "fp32_divergence_margins": margin_report, "fp32_near_tie_counts": tie_report})
    print(json.dumps(margin_report, indent=1)[:3000])
    print(json.dumps(tie_report, indent=1))
    print(f"[compare] wrote {out}")


def _tokens_through_word(r: dict, k: int) -> int:
    """Number of generated tokens needed to produce the first k words of the response."""
    text = r["response"]
    pos = 0
    for word in words(text)[:k]:
        pos = text.find(word, pos) + len(word)
    for j, e in enumerate(r["char_ends"]):
        if e >= pos:
            return j + 1
    return len(r["token_ids"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gen", "compare"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--prompts", default=BF16_RUNS["bf16_A40(mixed)"])
    ap.add_argument("--out_dir", default="outputs/qwen2.5-7b/fp32_check")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--fp32_runs", nargs="*", default=[], help="name=path pairs")
    args = ap.parse_args()
    if args.mode == "gen":
        run_gen(args)
    else:
        run_compare(args)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
