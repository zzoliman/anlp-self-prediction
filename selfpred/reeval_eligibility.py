"""Re-evaluate eligibility of the main-experiment object-level responses with the current exclusion_reason
(Midway Report rules + think_tag), in place (md/plans/06_main_object_gen.md).

Before the first rewrite, the original object_<pool>.jsonl files and summary.json are copied to
<tag>/midway_report_eligibility/ (never overwritten afterwards). Only the 'excluded' field is recomputed.

python -m selfpred.reeval_eligibility [--root outputs/main] [--tags qwen3-4b,qwen3-8b]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from selfpred.common import exclusion_reason, read_jsonl, write_json
from selfpred.gen_object import summarize

POOLS = ["train", "val", "test_wiki", "test_stories"]
BACKUP_DIR = "midway_report_eligibility"


def backup(d: Path) -> None:
    b = d / BACKUP_DIR
    if b.exists():
        print(f"[{d.name}] backup exists, kept as is: {b}")
        return
    b.mkdir()
    for name in [f"object_{p}.jsonl" for p in POOLS] + ["summary.json"]:
        shutil.copy2(d / name, b / name)
    print(f"[{d.name}] backed up originals to {b}")


def reeval_dir(d: Path) -> dict:
    backup(d)
    summary, changes = {}, {}
    for p in POOLS:
        path = d / f"object_{p}.jsonl"
        rows = read_jsonl(path)
        # "old" = Midway Report eligibility from the backup, so reruns report the same changes
        midway = {r["prompt_id"]: r["excluded"] for r in read_jsonl(d / BACKUP_DIR / path.name)}
        old_elig = sum(v is None for v in midway.values())
        changed = []
        for r in rows:
            new = exclusion_reason(r["response"], r["string"])
            if new != midway[r["prompt_id"]]:
                changed.append({"prompt_id": r["prompt_id"], "old": midway[r["prompt_id"]], "new": new})
            r["excluded"] = new
        tmp = path.with_suffix(".jsonl.tmp")
        with open(tmp, "w") as f:
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        os.replace(tmp, path)
        summary[p] = summarize(rows)
        changes[p] = {
            "n": len(rows),
            "eligible_midway": old_elig,
            "eligible_new": sum(r["excluded"] is None for r in rows),
            "changed": changed,
        }
        c = changes[p]
        print(f"[{d.name}/{p}] eligible (midway -> new) {c['eligible_midway']} -> {c['eligible_new']} / {c['n']}  changed={changed}")
    write_json(d / "summary.json", summary)
    write_json(d / "eligibility_changes.json", changes)
    return changes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/main")
    ap.add_argument("--tags", default="", help="comma-separated model tags (default: every subdir of --root)")
    args = ap.parse_args()
    root = Path(args.root)
    tags = [t for t in args.tags.split(",") if t] or sorted(p.name for p in root.iterdir() if p.is_dir())
    for t in tags:
        reeval_dir(root / t)


if __name__ == "__main__":
    main()
