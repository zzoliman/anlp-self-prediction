"""Collect per-model probe summaries into one table (md/plans/04_model_probe.md, 05_continue_prompts.md).

python -m selfpred.compare_probe --roots outputs/prompt_probe_models outputs/prompt_probe_models_z \
    --out outputs/prompt_probe_models_z/summary.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Row order for the report (unknown tags are appended alphabetically)
ORDER = [
    "qwen2.5-7b", "qwen2.5-14b", "qwen2.5-32b",
    "qwen3-8b", "qwen3-14b", "qwen3-32b",
    "qwen3.5-9b", "qwen3.5-27b", "qwen3.6-27b",
]
PROMPT_ORDER = {"wiki": ["v0", "z1", "z2"], "stories": ["binder", "z1", "z2"]}
COLS = [
    ("copy", "copy"), ("eligible", "eligible"), ("short", "<13 words"), ("hit_max_tokens", "hit max_tokens"),
    ("first_eq_last", "first=last"), ("kth_word_leak", "y_k=s_k"), ("think_tag", "<think>"),
]


def _pct(v) -> str:
    return "–" if v is None else f"{v:.1%}"


def _split(r) -> str:
    """copy rate split by whether the given text ends with a sentence (older summaries lack it)."""
    if "n_ends_sentence" not in r:
        return "– | –"
    return (f"{_pct(r['copy_ends_sentence'])} (n={r['n_ends_sentence']}) | "
            f"{_pct(r['copy_mid_sentence'])} (n={r['n_mid_sentence']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", default=["outputs/prompt_probe_models"])
    ap.add_argument("--out", default=None, help="default: <last root>/summary.md")
    args = ap.parse_args()
    roots = [Path(r) for r in args.roots]
    out = Path(args.out) if args.out else roots[-1] / "summary.md"

    by_key = {}  # later roots override earlier ones for the same (model, domain, prompt)
    for root in roots:
        for f in sorted(root.glob("*/summary.json")):
            for r in json.loads(f.read_text()):
                by_key[(r["model"], r["domain"], r["prompt"])] = r
    rows = list(by_key.values())
    models = sorted({r["model"] for r in rows}, key=lambda m: (ORDER.index(m) if m in ORDER else len(ORDER), m))
    prompts = {
        d: sorted({r["prompt"] for r in rows if r["domain"] == d},
                  key=lambda p: (PROMPT_ORDER.get(d, []).index(p) if p in PROMPT_ORDER.get(d, []) else 99, p))
        for d in ("wiki", "stories")
    }

    lines = [f"# Object-level prompt probe across models ({', '.join(map(str, roots))})", ""]
    # pivot: copy and eligible per model x prompt
    for metric in ("copy", "eligible"):
        heads = [f"{d} {p}" for d in prompts for p in prompts[d]]
        lines += [f"## {metric} by model × prompt", "", "| model | " + " | ".join(heads) + " |",
                  "|---|" + "---|" * len(heads)]
        for m in models:
            cells = [_pct(by_key[(m, d, p)][metric]) if (m, d, p) in by_key else "" for d in prompts for p in prompts[d]]
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")

    for d in prompts:
        for p in prompts[d]:
            sub = [by_key[(m, d, p)] for m in models if (m, d, p) in by_key]
            lines += [
                f"## {d} / {p}",
                "",
                "| model | n | " + " | ".join(h for _, h in COLS)
                + " | copy\\|ends sent | copy\\|mid | mean words | exclusion reasons |",
                "|---|---|" + "---|" * len(COLS) + "---|---|---|---|",
            ]
            for r in sub:
                vals = " | ".join(_pct(r[k]) for k, _ in COLS)
                lines.append(f"| {r['model']} | {r['n']} | {vals} | {_split(r)} | {r['mean_words']:.1f} | {r['exclusions']} |")
            lines.append("")

    lines += ["## First 3 responses per model", ""]
    for m in models:
        for d in prompts:
            for p in prompts[d]:
                if (m, d, p) in by_key:
                    lines.append(f"### {m} — {d} / {p}")
                    lines += [f"- {e!r}" for e in by_key[(m, d, p)]["examples"]] + [""]

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print("\n".join(lines[: lines.index("## First 3 responses per model")]))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
