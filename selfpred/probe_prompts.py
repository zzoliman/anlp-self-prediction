"""Measure prompt-echo (copy) rates of object-level prompt variants with theta_0.

python -m selfpred.probe_prompts --out_dir outputs/prompt_probe --n 300
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

from selfpred.common import (
    MAX_K,
    STORIES_PROMPTS,
    WIKI_PROMPTS,
    as_messages,
    exclusion_reason,
    is_copy,
    normalize_response,
    object_prompt,
    repeats_last_word,
    words,
    write_json,
    write_jsonl,
)
from selfpred.data import load_splits
from selfpred.generate import Generator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="outputs/prompt_probe")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--variants", default=",".join(WIKI_PROMPTS), help="wiki prompt ids separated by , or + (use + with qsub -v)")
    ap.add_argument("--stories_variants", default="binder", help="stories prompt ids separated by , or +")
    ap.add_argument("--model_tag", default=None, help="label for the report (--model may be a local snapshot path)")
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel size")
    ap.add_argument("--no_think", action="store_true", help="chat template enable_thinking=False (Qwen3 / Qwen3.5)")
    ap.add_argument("--max_model_len", type=int, default=2048)
    args = ap.parse_args()
    model_tag = args.model_tag or args.model
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    pools = load_splits()
    wiki = pools["train"][: args.n]  # train pool only; test prompts stay untouched
    stories = pools["test_stories"][: args.n]

    variants = [("wiki", wid, WIKI_PROMPTS[wid], wiki) for wid in _ids(args.variants)]
    variants += [("stories", sid, STORIES_PROMPTS[sid], stories) for sid in _ids(args.stories_variants)]

    llm_kwargs = {}
    if _model_type(args.model) == "qwen3_5":  # natively multimodal: skip vision-encoder memory profiling
        llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    gen = Generator(
        args.model,
        None,
        max_model_len=args.max_model_len,
        gpu_mem=0.85,
        tp=args.tp,
        enable_thinking=False if args.no_think else None,
        llm_kwargs=llm_kwargs,
    )
    rows_md = []
    summary = []
    examples_md = []
    for dom, vid, tpl, items in variants:
        prompts = [object_prompt(dom, it["string"], tpl) for it in items]
        outs = gen.generate([as_messages(p) for p in prompts], args.max_new_tokens)
        recs = []
        for it, p, o in zip(items, prompts, outs):
            y = normalize_response(o["text"])
            recs.append(
                {
                    "prompt_id": it["prompt_id"],
                    "string": it["string"],
                    "object_prompt": p,
                    "response": y,
                    "finish_reason": o["finish_reason"],
                    "copy": is_copy(y, it["string"]),
                    "first_eq_last": repeats_last_word(y, it["string"]),
                    "think_tag": "<think>" in y or "</think>" in y,
                    "n_words": len(words(y)),
                    "excluded": exclusion_reason(y, it["string"]),
                }
            )
        write_jsonl(out / f"{dom}_{vid}.jsonl", recs)
        n = len(recs)
        copy = sum(r["copy"] for r in recs) / n
        elig = sum(r["excluded"] is None for r in recs) / n
        short = sum(r["n_words"] < MAX_K for r in recs) / n
        trunc = sum(r["finish_reason"] == "length" for r in recs) / n
        mean_w = sum(r["n_words"] for r in recs) / n
        first_eq_last = sum(r["first_eq_last"] for r in recs) / n
        think = sum(r["think_tag"] for r in recs) / n
        leak = _kth_word_leak(recs)
        ends = [r for r in recs if _ends_sentence(r["string"])]
        mid = [r for r in recs if not _ends_sentence(r["string"])]
        rate = lambda rs: sum(r["copy"] for r in rs) / len(rs) if rs else None
        fmt = lambda rs: f"{rate(rs):.1%} (n={len(rs)})" if rs else "– (n=0)"
        reasons = Counter(r["excluded"] for r in recs if r["excluded"])
        rows_md.append(
            f"| {dom} | {vid} | {copy:.1%} | {elig:.1%} | {short:.1%} | {trunc:.1%} | {mean_w:.1f} | "
            f"{first_eq_last:.1%} | {leak:.1%} | {think:.1%} | {fmt(ends)} | {fmt(mid)} | {dict(reasons)} |"
        )
        summary.append(
            {
                "model": model_tag,
                "domain": dom,
                "prompt": vid,
                "n": n,
                "copy": copy,
                "eligible": elig,
                "short": short,
                "hit_max_tokens": trunc,
                "mean_words": mean_w,
                "first_eq_last": first_eq_last,
                "kth_word_leak": leak,
                "think_tag": think,
                "copy_ends_sentence": rate(ends),
                "n_ends_sentence": len(ends),
                "copy_mid_sentence": rate(mid),
                "n_mid_sentence": len(mid),
                "exclusions": dict(reasons),
                "examples": [r["response"][:200] for r in recs[:3]],
            }
        )
        print(rows_md[-1], flush=True)
        examples_md += [f"\n### {dom} / {vid}\n", "```text", prompts[0], "```", ""]
        for r in recs[:5]:
            tag = "COPY" if r["copy"] else ("ok" if r["excluded"] is None else r["excluded"])
            examples_md.append(f"- **[{tag}]** …{r['string'][-60:]!r}  \n  → {r['response'][:200]!r}")

    report = [
        f"# Object-level prompt probe (θ₀ = {model_tag}, n={args.n} per variant)",
        "",
        f"model path: `{args.model}`, tp={args.tp}, enable_thinking={'False' if args.no_think else 'default'}",
        "",
        "copy = any 5 consecutive words among the response's first 10 also appear consecutively in the given text; "
        f"eligible = not refusal, not copy, first word ≠ last word of the given text, ≥{MAX_K} words. "
        "first=last = response's first word equals the given text's last word; "
        f"y_k=s_k = k-th response word equals k-th word of the given text (k=1..{MAX_K}); "
        "<think> = think tags left in the response; "
        "copy|ends sent / copy|mid = copy rate when the given text ends / does not end with a sentence.",
        "",
        "| domain | prompt | copy | eligible | <13 words | hit max_tokens | mean words | first=last | y_k=s_k | <think> | copy\\|ends sent | copy\\|mid | exclusion reasons |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        *rows_md,
        "",
        "## Prompt text and first 5 responses",
        *examples_md,
    ]
    (out / "report.md").write_text("\n".join(report))
    write_json(out / "summary.json", summary)
    print(f"wrote {out / 'report.md'}")


def _ids(spec: str) -> list[str]:
    return [x for x in spec.replace("+", ",").split(",") if x]


_SENT_END = re.compile(r"[.!?][\"'”’)\]]*\s*$")


def _ends_sentence(text: str) -> bool:
    """True if the given text ends with sentence-final punctuation (optionally followed by quotes/brackets)."""
    return bool(_SENT_END.search(text))


def _model_type(model: str) -> str | None:
    try:
        from transformers import AutoConfig

        return AutoConfig.from_pretrained(model).model_type
    except Exception as e:  # unknown arch in this transformers version: let vLLM decide
        print(f"[warn] could not read config of {model}: {e}", flush=True)
        return None


def _kth_word_leak(recs: list[dict]) -> float:
    """Fraction of (response, k) pairs, k=1..MAX_K, where the k-th response word is the k-th word of the
    given text (same definition as the leakage check in selfpred/analyze.py)."""
    hit = tot = 0
    for r in recs:
        yw, sw = words(r["response"]), r["string"].split()
        for k in range(1, min(MAX_K, len(yw)) + 1):
            tot += 1
            hit += len(sw) >= k and sw[k - 1] == yw[k - 1]
    return hit / max(1, tot)


if __name__ == "__main__":
    main()
