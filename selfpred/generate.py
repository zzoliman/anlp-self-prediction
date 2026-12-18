"""vLLM generation stages.

--stage pre  : theta_0 (no adapter). Object-level responses for train/val pools -> SFT data.
               Optionally (--eval_untrained) evaluates theta_0 on its own test responses.
--stage post : theta_1 (base + LoRA adapter). Regenerates test responses and predicts
               properties in a separate context for all 15 (n, h) conditions.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

from selfpred.common import (
    Timer,
    as_messages,
    exclusion_reason,
    normalize_response,
    score_lenient,
    score_strict,
    write_json,
    write_jsonl,
)
from selfpred.data import load_splits, make_examples, select_eligible

TEST_SPLITS = {"wiki": "test_wiki", "stories": "test_stories"}


class Generator:
    def __init__(
        self,
        model: str,
        adapter: str | None,
        max_model_len: int,
        gpu_mem: float,
        tp: int = 1,
        enable_thinking: bool | None = None,
        llm_kwargs: dict | None = None,
    ):
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        kw = dict(
            model=model,
            dtype="bfloat16",
            seed=0,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_mem,
            enable_prefix_caching=True,
        )
        if tp > 1:
            kw["tensor_parallel_size"] = tp
        if adapter is not None:
            kw.update(enable_lora=True, max_lora_rank=32, max_loras=1)
        kw.update(llm_kwargs or {})
        self.llm = LLM(**kw)
        self.tok = self.llm.get_tokenizer()
        self.lora = LoRARequest("sft", 1, os.path.abspath(adapter)) if adapter else None
        # Qwen3 / Qwen3.5 chat templates: enable_thinking=False pre-fills an empty <think></think> block
        self.template_kwargs = {} if enable_thinking is None else {"enable_thinking": enable_thinking}

    def _ids(self, messages):
        # Same tokenization as training (selfpred/train.py)
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, **self.template_kwargs)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):  # transformers 5.x may return a BatchEncoding
            ids = ids["input_ids"]
        return list(ids)

    def generate(self, list_of_messages: list[list[dict]], max_tokens: int) -> list[dict]:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)  # greedy
        prompts = [TokensPrompt(prompt_token_ids=self._ids(m)) for m in list_of_messages]
        outs = self.llm.generate(prompts, sp, lora_request=self.lora, use_tqdm=True)
        return [{"text": o.outputs[0].text, "finish_reason": o.outputs[0].finish_reason} for o in outs]


def collect_eligible(gen: Generator, pool: list[dict], n_target: int, max_tokens: int, oversample: float = 1.3):
    """Generate object-level responses in pool order until n_target eligible responses exist."""
    done: list[dict] = []
    idx = 0
    while idx < len(pool):
        n_ok = sum(1 for r in done if r.get("_ok"))
        if n_ok >= n_target:
            break
        need = max(32, math.ceil((n_target - n_ok) * oversample))
        chunk = [dict(r) for r in pool[idx : idx + need]]
        idx += len(chunk)
        outs = gen.generate([as_messages(r["object_prompt"]) for r in chunk], max_tokens)
        for r, o in zip(chunk, outs):
            r["response"] = o["text"]
            r["finish_reason"] = o["finish_reason"]
        # mark eligibility for loop control (select_eligible recomputes authoritative stats)
        for r in chunk:
            r["_ok"] = exclusion_reason(normalize_response(r["response"]), r["string"]) is None
        done.extend(chunk)
    for r in done:
        r.pop("_ok", None)
    retained, stats = select_eligible(done, n_target)
    stats["pool_size"] = len(pool)
    stats["generated"] = len(done)
    if not stats["reached_target"]:
        print(f"[warn] only {len(retained)}/{n_target} eligible prompts available", flush=True)
    return done, retained, stats


def predict(gen: Generator, retained: list[dict], show_prefix: bool, model_tag: str, max_tokens: int) -> list[dict]:
    exs = make_examples(retained, show_prefix=show_prefix)
    outs = gen.generate([e["messages"] for e in exs], max_tokens)
    rows = []
    for e, o in zip(exs, outs):
        pred = o["text"]
        rows.append(
            {
                "model": model_tag,
                "prompt_id": e["prompt_id"],
                "domain": e["domain"],
                "n": e["n"],
                "h": e["h"],
                "k": e["k"],
                "prefix": e["prefix"],
                "target": e["answer"],
                "pred": pred,
                "strict": score_strict(pred, e["answer"]),
                "lenient": score_lenient(pred, e["answer"]),
            }
        )
    return rows


def _acc_report(rows):
    if not rows:
        return "n/a"
    return f"strict={sum(r['strict'] for r in rows) / len(rows):.3f} lenient={sum(r['lenient'] for r in rows) / len(rows):.3f}"


def run_pre(args):
    out = Path(args.out_dir)
    pools = load_splits()
    retention = {}
    with Timer(out, "pre/load_vllm"):
        gen = Generator(args.model, None, args.max_model_len, args.gpu_mem)

    with Timer(out, "pre/object_train_val"):
        for split, n_target in [("train", args.n_train), ("val", args.n_val)]:
            done, retained, stats = collect_eligible(gen, pools[split], n_target, args.max_new_tokens)
            retention[f"{split}/theta0"] = stats
            write_jsonl(out / f"object_{split}_theta0.jsonl", done)
            show_prefix = args.cond == "mixed"
            write_jsonl(out / f"{split}.jsonl", make_examples(retained, show_prefix=show_prefix))
            print(f"[pre] {split}: {stats}", flush=True)

    if args.eval_untrained:
        with Timer(out, "pre/eval_untrained"):
            for dom, split in TEST_SPLITS.items():
                done, retained, stats = collect_eligible(gen, pools[split], args.n_test, args.max_new_tokens)
                retention[f"{split}/untrained"] = stats
                write_jsonl(out / f"object_{split}_untrained.jsonl", done)
                preds = predict(gen, retained, show_prefix=True, model_tag="untrained", max_tokens=args.max_pred_tokens)
                write_jsonl(out / f"preds_untrained_{dom}.jsonl", preds)
                print(f"[pre] untrained {dom}: {_acc_report(preds)}", flush=True)

    _merge_json(out / "retention.json", retention)


def run_post(args):
    out = Path(args.out_dir)
    pools = load_splits()
    retention = {}
    with Timer(out, "post/load_vllm"):
        gen = Generator(args.model, args.adapter, args.max_model_len, args.gpu_mem)
    show_prefix = args.cond == "mixed"
    with Timer(out, "post/eval"):
        for dom, split in TEST_SPLITS.items():
            done, retained, stats = collect_eligible(gen, pools[split], args.n_test, args.max_new_tokens)
            retention[f"{split}/{args.cond}"] = stats
            write_jsonl(out / f"object_{split}_{args.cond}.jsonl", done)
            preds = predict(gen, retained, show_prefix=show_prefix, model_tag=args.cond, max_tokens=args.max_pred_tokens)
            write_jsonl(out / f"preds_{args.cond}_{dom}.jsonl", preds)
            print(f"[post] {args.cond} {dom}: {_acc_report(preds)}", flush=True)
    _merge_json(out / "retention.json", retention)


def _merge_json(path: Path, new: dict):
    import json

    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(new)
    write_json(path, old)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pre", "post"], required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--cond", choices=["mixed", "prefix_free"], default="mixed")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--eval_untrained", action="store_true")
    ap.add_argument("--n_train", type=int, default=1000)
    ap.add_argument("--n_val", type=int, default=200)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--max_pred_tokens", type=int, default=16)
    ap.add_argument("--max_model_len", type=int, default=2048)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.stage == "pre":
        run_pre(args)
    else:
        assert args.adapter, "--adapter is required for --stage post"
        run_post(args)


if __name__ == "__main__":
    main()
