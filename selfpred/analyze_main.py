"""Aggregate the Qwen3 main experiment (md/plans/07_main_sft.md). CPU only; run in the `self-prediction` env.

python -m selfpred.analyze_main --root outputs/main [--tags qwen3-4b,qwen3-8b]

Series per model and test domain (accuracy of predicting y_{n+h}, 15 (n, h) conditions, prompt-level bootstrap CI):
  sft_mixed       prefix-conditioned SFT (best LR on wiki val), pc format, its own post-SFT test responses
  majority_mixed  mode of the k-th word over sft_mixed's retained test responses (same domain), same eval rows
  untrained_pc    theta_0, pc format, theta_0 test responses
  sft_pf          prefix-free SFT (best LR), pf_eval format, its own post-SFT test responses
  majority_pf     mode of the k-th word over sft_pf's retained test responses, same eval rows
  untrained_pf    theta_0, pf_eval format, theta_0 test responses
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from selfpred.analyze import INK, MUTED, _style_ax, bootstrap, matrix, plot_main
from selfpred.common import CONDITIONS, H_SET, N_SET, read_jsonl, score_lenient, score_strict, target_word

DOMAINS = {"wiki": "Wikipedia (held-out)", "stories": "Stories (out-of-domain)"}
TEST_POOLS = {"wiki": "test_wiki", "stories": "test_stories"}
SERIES = {
    "sft_mixed": ("sft/mixed/test/preds_{dom}.jsonl", "Prefix-conditioned SFT"),
    "majority_mixed": (None, "Majority word (PC-SFT test responses)"),
    "untrained_pc": ("untrained/preds_pc_{dom}.jsonl", "Untrained, prefix-conditioned prompt"),
    "sft_pf": ("sft/prefix_free/test/preds_{dom}.jsonl", "Prefix-free SFT"),
    "majority_pf": (None, "Majority word (PF-SFT test responses)"),
    "untrained_pf": ("untrained/preds_pf_eval_{dom}.jsonl", "Untrained, prefix-free prompt"),
}
FAMILIES = {
    "pc": ["sft_mixed", "untrained_pc", "majority_mixed"],
    "pf": ["sft_pf", "untrained_pf", "majority_pf"],
}
STYLE = {  # slot 1 = SFT, slot 3 = untrained, gray dashed = majority (fixed across both families)
    "sft_mixed": dict(color="#2a78d6", marker="o", ls="-"),
    "sft_pf": dict(color="#2a78d6", marker="o", ls="-"),
    "untrained_pc": dict(color="#1baf7a", marker="^", ls="-"),
    "untrained_pf": dict(color="#1baf7a", marker="^", ls="-"),
    "majority_mixed": dict(color="#8a8984", marker=None, ls="--"),
    "majority_pf": dict(color="#8a8984", marker=None, ls="--"),
}


def md_table(df, index: bool = True) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    df = df.reset_index() if index else df
    cols = [str(c) for c in df.columns]
    rows = [" | ".join(str(v) for v in r) for r in df.itertuples(index=False)]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + [f"| {r} |" for r in rows])


def majority(tdir: Path, dom: str, eval_rows: list[dict]) -> list[dict]:
    """Mode of the k-th word over the SFT model's retained test responses of this domain."""
    ids = {r["prompt_id"] for r in eval_rows}
    resp = [r["response"] for r in read_jsonl(tdir / f"object_{TEST_POOLS[dom]}.jsonl") if r["prompt_id"] in ids]
    assert len(resp) == len(ids), (tdir, dom)
    mode = {k: Counter(target_word(y, k) for y in resp).most_common(1)[0][0] for k in sorted({n + h for n, h in CONDITIONS})}
    return [{**r, "pred": mode[r["k"]], "strict": score_strict(mode[r["k"]], r["target"]),
             "lenient": score_lenient(mode[r["k"]], r["target"])} for r in eval_rows]


def load_series(d: Path) -> dict[tuple[str, str], list[dict]]:
    out = {}
    for s, (pat, _) in SERIES.items():
        for dom in DOMAINS:
            if pat and (d / pat.format(dom=dom)).exists():
                out[(s, dom)] = read_jsonl(d / pat.format(dom=dom))
    for s, src, sub in [("majority_mixed", "sft_mixed", "mixed"), ("majority_pf", "sft_pf", "prefix_free")]:
        for dom in DOMAINS:
            if (src, dom) in out:
                out[(s, dom)] = majority(d / "sft" / sub / "test", dom, out[(src, dom)])
    return out


def plot_family(res: dict, series: list[str], out_path: Path, metric: str, title: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    doms = [d for d in DOMAINS if any((s, d) in res for s in series)]
    if not doms:
        return
    fig, axes = plt.subplots(len(H_SET), len(doms), figsize=(5.2 * len(doms), 2.7 * len(H_SET)), sharey=True, sharex=True, squeeze=False)
    ymax = max(res[(s, d)]["hi"].max() for s in series for d in doms if (s, d) in res)
    for i, h in enumerate(H_SET):
        js = [CONDITIONS.index((n, h)) for n in N_SET]
        for j, d in enumerate(doms):
            ax = axes[i][j]
            for s in series:
                if (s, d) not in res:
                    continue
                r, st = res[(s, d)], STYLE[s]
                y, lo, hi = r["acc"][js], r["lo"][js], r["hi"][js]
                ax.plot(N_SET, y, color=st["color"], ls=st["ls"], lw=2, marker=st["marker"], ms=5, mec="white", mew=1, label=SERIES[s][1])
                if not s.startswith("majority"):
                    ax.fill_between(N_SET, lo, hi, color=st["color"], alpha=0.12, lw=0)
            _style_ax(ax)
            if i == 0:
                ax.set_title(DOMAINS[d], fontsize=10, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel(f"h = {h}\naccuracy ({metric})", fontsize=9, color=INK)
            if i == len(H_SET) - 1:
                ax.set_xlabel("Observed prefix length n (words)", fontsize=9, color=INK)
    axes[0][0].set_ylim(0, min(1.0, ymax * 1.15 + 0.02))
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle(title, fontsize=10, color=MUTED, x=0.01, y=0.995, ha="left", va="top")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.97), ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def val_sweep(d: Path, tag: str) -> list[dict]:
    rows = []
    for cond in ("mixed", "prefix_free"):
        cdir = d / "sft" / cond
        best = json.loads((cdir / "best.json").read_text())["best_lr"] if (cdir / "best.json").exists() else None
        for p in sorted(cdir.glob("lr*/val_metrics.json")):
            m = json.loads(p.read_text())
            ti = p.parent / "train_info.json"
            tinfo = json.loads(ti.read_text()) if ti.exists() else {}
            rows.append({"model": tag, "cond": cond, "lr": m["lr"], "val_strict": m["strict"], "val_lenient": m["lenient"],
                         "val_retained": m["retention"]["retained"], "val_candidates": m["retention"]["candidates_processed"],
                         "train_loss": tinfo.get("train_loss"), "val_loss": tinfo.get("val_loss"), "best": m["lr"] == best})
    return rows


def analyze_tag(d: Path, tag: str, n_boot: int) -> list[dict]:
    import pandas as pd

    out = d / "results"
    out.mkdir(exist_ok=True)
    preds = load_series(d)
    csv, res = [], {"strict": {}, "lenient": {}}
    for metric in res:
        for (s, dom), rows in preds.items():
            M = matrix(rows, metric)
            acc, lo, hi = bootstrap(M, n_boot)
            res[metric][(s, dom)] = {"acc": acc, "lo": lo, "hi": hi, "N": M.shape[0]}
            for j, (n, h) in enumerate(CONDITIONS):
                csv.append(dict(model=tag, series=s, domain=dom, metric=metric, n=n, h=h, k=n + h, acc=round(acc[j], 4),
                                ci_lo=round(lo[j], 4), ci_hi=round(hi[j], 4), N=M.shape[0]))
    df = pd.DataFrame(csv)
    df.to_csv(out / "results.csv", index=False)
    sweep = pd.DataFrame(val_sweep(d, tag))
    sweep.to_csv(out / "val_sweep.csv", index=False)

    for metric in res:
        sfx = "" if metric == "strict" else "_lenient"
        plot_main({("mixed", dom): v for (s, dom), v in res[metric].items() if s == "sft_mixed"}, out / f"main_plot{sfx}.png", metric)
        for fam, series in FAMILIES.items():
            title = f"{tag}: {'prefix-conditioned' if fam == 'pc' else 'prefix-free'} family, 95% bootstrap CI"
            plot_family(res[metric], series, out / f"{fam}_family{sfx}.png", metric, title)

    # summary.md: mean accuracy over n per (series, domain, h)
    lines = [f"# {tag}: main experiment results", ""]
    if len(sweep):
        lines += ["## LR sweep (wiki val, mean over 15 conditions)", "", md_table(sweep, index=False), ""]
    for metric in ("strict", "lenient"):
        sub = df[df.metric == metric]
        if not len(sub):
            continue
        t = sub.groupby(["domain", "series", "h"]).acc.mean().unstack("h").round(3)
        t["all"] = sub.groupby(["domain", "series"]).acc.mean().round(3)
        t["N"] = sub.groupby(["domain", "series"]).N.first()
        lines += [f"## Accuracy ({metric}), mean over n", "", md_table(t), ""]
    ret = []
    for cond in ("mixed", "prefix_free"):
        p = d / "sft" / cond / "test" / "retention.json"
        if p.exists():
            for pool, st in json.loads(p.read_text()).items():
                ret.append({"cond": cond, "pool": pool, **{k: st[k] for k in ("retained", "target", "candidates_processed", "retention_rate")},
                            "exclusions": st["exclusion_reasons"]})
    if ret:
        lines += ["## Post-SFT test retention", "", md_table(pd.DataFrame(ret), index=False), ""]
    (out / "summary.md").write_text("\n".join(lines))
    print(f"[analyze_main] {tag}: {len(preds)} series x domain -> {out}", flush=True)
    return csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/main")
    ap.add_argument("--tags", default="qwen3-4b,qwen3-8b,qwen3-14b,qwen3-32b")
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()
    root = Path(args.root)
    allrows = []
    for tag in args.tags.split(","):
        if (root / tag / "sft").exists() or (root / tag / "untrained").exists():
            allrows += analyze_tag(root / tag, tag, args.n_boot)
    if allrows:
        import pandas as pd

        pd.DataFrame(allrows).to_csv(root / "results_all.csv", index=False)
        print(f"[analyze_main] wrote {root / 'results_all.csv'}")


if __name__ == "__main__":
    main()
