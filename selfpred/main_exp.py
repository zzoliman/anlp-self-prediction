"""Qwen3 main experiment stages (md/plans/07_main_sft.md). Outputs under <root>/<tag>/ (default outputs/main).

prep      (CPU)  SFT data from theta_0 responses: first 1000 eligible wiki-train / 200 wiki-val
                  -> sft_data/mixed/{train,val}.jsonl (fmt pc), sft_data/prefix_free/{train,val}.jsonl (fmt pf_train)
eval_val  (GPU)  adapter sft/<cond>/lr<lr>: object-level responses on the wiki-val pool until 200 eligible,
                  then predictions for all 15 (n, h) in the cond's evaluation format -> val_metrics.json
test      (GPU)  pick the best lr on val (mean strict over 15 conditions, ties -> lower lr), or use --fixed_lr,
                  then the same on test_wiki / test_stories (500 eligible each)
untrained (GPU)  theta_0 predictions on its own first 500 eligible test responses (outputs/main/<tag>/object_test_*.jsonl)
                  in both formats (pc, pf_eval)

Evaluation format per condition: mixed -> pc, prefix_free -> pf_eval.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from selfpred.common import (
    CONDITIONS,
    as_messages,
    read_jsonl,
    score_lenient,
    score_strict,
    write_json,
    write_jsonl,
)
from selfpred.data import load_splits, make_examples_fmt
from selfpred.gen_object import TEMPLATES, pool_items

THETA0_ROOT = Path("outputs/main")  # theta_0 object-level responses (plan 06)
CONDS = {"mixed": {"train_fmt": "pc", "eval_fmt": "pc"}, "prefix_free": {"train_fmt": "pf_train", "eval_fmt": "pf_eval"}}
TEST_POOLS = {"wiki": "test_wiki", "stories": "test_stories"}
LRS = ["1e-5", "2e-5", "5e-5"]


def first_eligible(tag: str, pool: str, n: int) -> list[dict]:
    rows = [r for r in read_jsonl(THETA0_ROOT / tag / f"object_{pool}.jsonl") if r["excluded"] is None]
    assert len(rows) >= n, (tag, pool, len(rows), n)
    return rows[:n]


def run_prep(args):
    out = Path(args.root) / args.tag / "sft_data"
    retained = {}
    for split, n in [("train", args.n_train), ("val", args.n_val)]:
        rows = first_eligible(args.tag, split, n)
        retained[split] = [r["prompt_id"] for r in rows]
        for cond, c in CONDS.items():
            write_jsonl(out / cond / f"{split}.jsonl", make_examples_fmt(rows, c["train_fmt"], TEMPLATES))
    for dom, pool in TEST_POOLS.items():  # theta_0 test labels for the untrained baselines
        retained[pool] = [r["prompt_id"] for r in first_eligible(args.tag, pool, args.n_test)]
    write_json(out / "retained.json", retained)
    print(f"[prep] {args.tag}: " + ", ".join(f"{k}={len(v)}" for k, v in retained.items()), flush=True)


def predict(engine, retained: list[dict], fmt: str, model_label: str, cond: str, max_tokens: int, log: str) -> list[dict]:
    exs = make_examples_fmt(retained, fmt, TEMPLATES)
    outs = engine.generate([e["messages"] for e in exs], max_tokens, log=log)
    rows = []
    for e, o in zip(exs, outs):
        pred = o["raw_response"]
        rows.append(
            {
                "model": model_label,
                "cond": cond,
                "fmt": fmt,
                "prompt_id": e["prompt_id"],
                "domain": e["domain"],
                "n": e["n"],
                "h": e["h"],
                "k": e["k"],
                "prefix": e["prefix"],
                "prompt": e["messages"][-1]["content"],
                "target": e["answer"],
                "pred": pred,
                "pred_finish_reason": o["finish_reason"],
                "strict": score_strict(pred, e["answer"]),
                "lenient": score_lenient(pred, e["answer"]),
            }
        )
    return rows


def metrics(rows: list[dict]) -> dict:
    n = len(rows)
    by = {}
    for nn, h in CONDITIONS:
        rs = [r for r in rows if r["n"] == nn and r["h"] == h]
        by[f"n{nn}_h{h}"] = {"strict": round(sum(r["strict"] for r in rs) / len(rs), 4), "N": len(rs)} if rs else None
    return {
        "n_examples": n,
        "n_prompts": len({r["prompt_id"] for r in rows}),
        "strict": round(sum(r["strict"] for r in rows) / n, 6) if n else None,
        "lenient": round(sum(r["lenient"] for r in rows) / n, 6) if n else None,
        "by_condition": by,
    }


def _engine(args, adapter):
    from selfpred.hf_engine import HFEngine

    return HFEngine(args.model, adapter=adapter, require_gpu=args.require_gpu)


def _object_rows(done: list[dict]) -> list[dict]:
    keep = ("prompt_id", "domain", "split", "title", "string", "object_prompt", "prompt_template", "token_ids",
            "margins", "char_ends", "raw_response", "response", "finish_reason", "excluded")
    return [{k: r.get(k) for k in keep} for r in done]


def run_eval_val(args):
    from selfpred.hf_engine import collect_eligible

    d = Path(args.root) / args.tag / "sft" / args.cond / f"lr{args.lr}"
    t0 = time.time()
    eng = _engine(args, str(d / "adapter"))
    items = pool_items(load_splits(), "val")
    done, retained, stats = collect_eligible(eng, items, args.n_val, args.max_new_tokens, log="val/object")
    write_jsonl(d / "object_val.jsonl", _object_rows(done))
    preds = predict(eng, retained, CONDS[args.cond]["eval_fmt"], f"sft_{args.cond}", args.cond, args.max_pred_tokens, log="val/pred")
    write_jsonl(d / "preds_val.jsonl", preds)
    m = {"cond": args.cond, "lr": args.lr, "retention": stats, **metrics(preds)}
    write_json(d / "val_metrics.json", m)
    write_json(d / "eval_val_meta.json", {**eng.info, "elapsed_min": round((time.time() - t0) / 60, 2)})
    print(f"[eval_val] {args.tag} {args.cond} lr{args.lr}: strict={m['strict']} lenient={m['lenient']} retention={stats}", flush=True)


def select_best(cdir: Path, lrs: list[str]) -> dict:
    cands = []
    for lr in lrs:
        p = cdir / f"lr{lr}" / "val_metrics.json"
        assert p.exists(), f"missing {p}"
        m = json.loads(p.read_text())
        cands.append({"lr": lr, "strict": m["strict"], "lenient": m["lenient"], "val_retained": m["retention"]["retained"]})
    # highest mean strict accuracy; ties -> lower lr
    best = sorted(cands, key=lambda c: (-c["strict"], float(c["lr"])))[0]
    return {"best_lr": best["lr"], "criterion": "mean strict accuracy over 15 (n,h) on wiki val; ties -> lower lr", "candidates": cands}


def run_test(args):
    from selfpred.hf_engine import collect_eligible

    cdir = Path(args.root) / args.tag / "sft" / args.cond
    if args.fixed_lr:  # no LR sweep: evaluate the adapter trained with this lr
        assert (cdir / f"lr{args.fixed_lr}" / "adapter").exists(), f"no adapter for lr{args.fixed_lr}"
        best = {"best_lr": args.fixed_lr, "criterion": "fixed lr (no LR sweep)", "candidates": []}
    else:
        best = select_best(cdir, args.lrs.split(","))
    write_json(cdir / "best.json", best)
    print(f"[test] {args.tag} {args.cond}: {best}", flush=True)
    t0 = time.time()
    eng = _engine(args, str(cdir / f"lr{best['best_lr']}" / "adapter"))
    pools = load_splits()
    out = cdir / "test"
    retention = {}
    for dom, pool in TEST_POOLS.items():
        done, retained, stats = collect_eligible(eng, pool_items(pools, pool), args.n_test, args.max_new_tokens, log=f"{dom}/object")
        retention[pool] = stats
        write_jsonl(out / f"object_{pool}.jsonl", _object_rows(done))
        preds = predict(eng, retained, CONDS[args.cond]["eval_fmt"], f"sft_{args.cond}", args.cond, args.max_pred_tokens, log=f"{dom}/pred")
        write_jsonl(out / f"preds_{dom}.jsonl", preds)
        m = metrics(preds)
        print(f"[test] {args.cond} {dom}: strict={m['strict']} lenient={m['lenient']} retention={stats}", flush=True)
    write_json(out / "retention.json", retention)
    write_json(out / "meta.json", {**eng.info, "best_lr": best["best_lr"], "elapsed_min": round((time.time() - t0) / 60, 2)})


def run_untrained(args):
    t0 = time.time()
    eng = _engine(args, None)
    out = Path(args.root) / args.tag / "untrained"
    for dom, pool in TEST_POOLS.items():
        retained = first_eligible(args.tag, pool, args.n_test)
        for fmt, cond in [("pc", "mixed"), ("pf_eval", "prefix_free")]:
            preds = predict(eng, retained, fmt, "untrained", cond, args.max_pred_tokens, log=f"{dom}/{fmt}")
            write_jsonl(out / f"preds_{fmt}_{dom}.jsonl", preds)
            m = metrics(preds)
            print(f"[untrained] {fmt} {dom}: strict={m['strict']} lenient={m['lenient']}", flush=True)
    write_json(out / "meta.json", {**eng.info, "n_test": args.n_test, "elapsed_min": round((time.time() - t0) / 60, 2)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "eval_val", "test", "untrained"])
    ap.add_argument("--tag", required=True, help="model tag, e.g. qwen3-8b (theta_0 responses in outputs/main/<tag>)")
    ap.add_argument("--model", default=None, help="local snapshot path (GPU stages)")
    ap.add_argument("--root", default="outputs/main")
    ap.add_argument("--cond", choices=list(CONDS))
    ap.add_argument("--lr", default=None)
    ap.add_argument("--lrs", default=",".join(LRS))
    ap.add_argument("--fixed_lr", default=None, help="test stage: skip LR selection and use this lr")
    ap.add_argument("--n_train", type=int, default=1000)
    ap.add_argument("--n_val", type=int, default=200)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--max_pred_tokens", type=int, default=16)
    ap.add_argument("--require_gpu", default="H200")
    args = ap.parse_args()
    if args.stage != "prep":
        assert args.model, "--model is required"
    if args.stage in ("eval_val", "test"):
        assert args.cond, "--cond is required"
    if args.stage == "eval_val":
        assert args.lr, "--lr is required"
    {"prep": run_prep, "eval_val": run_eval_val, "test": run_test, "untrained": run_untrained}[args.stage](args)


if __name__ == "__main__":
    main()
