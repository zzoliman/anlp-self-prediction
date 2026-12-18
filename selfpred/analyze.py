"""Aggregate predictions: A(n,h) with prompt-level bootstrap CIs, majority baseline, plots, summary.

Expected layout (any missing run is skipped):
  <root>/mixed/preds_mixed_{wiki,stories}.jsonl
  <root>/mixed/preds_untrained_{wiki,stories}.jsonl
  <root>/mixed/object_train_theta0.jsonl          (majority baseline source)
  <root>/prefix_free/preds_prefix_free_{wiki,stories}.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from selfpred.common import CONDITIONS, H_SET, N_SET, read_jsonl, score_lenient, score_strict, target_word, write_json

DOMAINS = {"wiki": "Wikipedia (held-out)", "stories": "Stories (out-of-domain)"}
MODEL_LABELS = {
    "mixed": "Prefix-conditioned SFT",
    "prefix_free": "Prefix-free SFT",
    "untrained": "Untrained (θ₀)",
    "majority": "Majority word (train)",
}
# Categorical slots 1-3 of the reference palette (fixed order, never cycled)
H_COLORS = {1: "#2a78d6", 3: "#eb6834", 5: "#1baf7a"}
H_MARKERS = {1: "o", 3: "s", 5: "^"}
MODEL_STYLE = {
    "mixed": dict(color="#2a78d6", marker="o", ls="-"),
    "prefix_free": dict(color="#eb6834", marker="s", ls="-"),
    "untrained": dict(color="#1baf7a", marker="^", ls="-"),
    "majority": dict(color="#8a8984", marker=None, ls="--"),
}
INK, MUTED, GRID = "#1f1f1e", "#5f5e5a", "#e4e3df"


def find_preds(root: Path) -> dict[tuple[str, str], list[dict]]:
    out = {}
    for model, sub in [("mixed", "mixed"), ("untrained", "mixed"), ("prefix_free", "prefix_free")]:
        for dom in DOMAINS:
            p = root / sub / f"preds_{model}_{dom}.jsonl"
            if p.exists():
                out[(model, dom)] = read_jsonl(p)
    return out


def majority_preds(root: Path, eval_rows: list[dict]) -> list[dict] | None:
    """Predict the most frequent training-set word at each position k (pre-SFT train labels)."""
    src = root / "mixed" / "object_train_theta0.jsonl"
    if not src.exists():
        src = root / "prefix_free" / "object_train_theta0.jsonl"
    if not src.exists():
        return None
    train = [r for r in read_jsonl(src) if r.get("excluded", "x") is None]
    mode = {}
    for k in sorted({n + h for n, h in CONDITIONS}):
        c = Counter(target_word(r["response"], k) for r in train)
        mode[k] = c.most_common(1)[0][0]
    rows = []
    for r in eval_rows:
        pred = mode[r["k"]]
        rows.append({**r, "model": "majority", "pred": pred, "strict": score_strict(pred, r["target"]), "lenient": score_lenient(pred, r["target"])})
    return rows


def matrix(rows: list[dict], metric: str):
    """prompts x 15 conditions (0/1). All 15 conditions of a prompt share a row."""
    col = {c: j for j, c in enumerate(CONDITIONS)}
    by_p = defaultdict(lambda: np.full(len(CONDITIONS), np.nan))
    for r in rows:
        by_p[r["prompt_id"]][col[(r["n"], r["h"])]] = float(r[metric])
    M = np.stack(list(by_p.values()))
    assert not np.isnan(M).any(), "missing conditions for some prompts"
    return M


def bootstrap(M: np.ndarray, B: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, M.shape[0], size=(B, M.shape[0]))
    boots = M[idx].mean(axis=1)  # B x 15
    return M.mean(0), np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)


def _style_ax(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xticks(N_SET)


def plot_main(res, out_path: Path, metric: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    doms = [d for d in DOMAINS if ("mixed", d) in res]
    if not doms:
        return
    fig, axes = plt.subplots(1, len(doms), figsize=(5.2 * len(doms), 3.8), sharey=True, squeeze=False)
    ymax = max(res[("mixed", d)]["hi"].max() for d in doms)
    ytop = min(1.0, ymax * 1.15 + 0.02)
    for ax, d in zip(axes[0], doms):
        r = res[("mixed", d)]
        ends = {}
        for h in H_SET:
            js = [CONDITIONS.index((n, h)) for n in N_SET]
            y, lo, hi = r["acc"][js], r["lo"][js], r["hi"][js]
            ax.errorbar(N_SET, y, yerr=[y - lo, hi - y], color=H_COLORS[h], marker=H_MARKERS[h], ms=6, lw=2,
                        capsize=3, elinewidth=1, label=f"h = {h}", mec="white", mew=1)
            ends[h] = y[-1]
        # direct labels at line ends, nudged apart so they never overlap
        gap, placed = 0.045 * ytop, []
        for h, yv in sorted(ends.items(), key=lambda kv: kv[1]):
            yv = max(yv, placed[-1] + gap) if placed else yv
            placed.append(yv)
            ax.annotate(f"h={h}", (N_SET[-1], yv), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK)
        _style_ax(ax)
        ax.set_title(f"{DOMAINS[d]}  (N={r['N']} prompts)", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Observed prefix length n (words)", fontsize=9, color=INK)
        ax.set_xlim(-0.5, N_SET[-1] + 1.6)
    axes[0][0].set_ylabel(f"Exact-match accuracy ({metric})", fontsize=9, color=INK)
    axes[0][0].set_ylim(0, ytop)
    axes[0][-1].legend(frameon=False, fontsize=9, loc="upper left", title="Horizon", title_fontsize=9)
    fig.suptitle("Prefix-conditioned self-prediction of the k = n + h-th word (95% bootstrap CI)", fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_baselines(res, out_path: Path, metric: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    doms = [d for d in DOMAINS if any((m, d) in res for m in MODEL_STYLE)]
    if not doms:
        return
    fig, axes = plt.subplots(len(H_SET), len(doms), figsize=(5.2 * len(doms), 2.7 * len(H_SET)), sharey=True, sharex=True, squeeze=False)
    ymax = max(v["hi"].max() for v in res.values())
    for i, h in enumerate(H_SET):
        js = [CONDITIONS.index((n, h)) for n in N_SET]
        for j, d in enumerate(doms):
            ax = axes[i][j]
            for m, st in MODEL_STYLE.items():
                if (m, d) not in res:
                    continue
                r = res[(m, d)]
                y, lo, hi = r["acc"][js], r["lo"][js], r["hi"][js]
                ax.plot(N_SET, y, color=st["color"], ls=st["ls"], lw=2, marker=st["marker"], ms=5, mec="white", mew=1, label=MODEL_LABELS[m])
                if m != "majority":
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
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="e.g. outputs/qwen2.5-7b/word")
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()
    root = Path(args.root)

    preds = find_preds(root)
    if ("mixed", "wiki") in preds or ("mixed", "stories") in preds:
        for d in DOMAINS:
            if ("mixed", d) in preds:
                mj = majority_preds(root, preds[("mixed", d)])
                if mj:
                    preds[("majority", d)] = mj
    if not preds:
        print(f"[analyze] no predictions under {root}")
        return

    csv_rows, results = [], {"strict": {}, "lenient": {}}
    for metric in ("strict", "lenient"):
        for key, rows in preds.items():
            M = matrix(rows, metric)
            acc, lo, hi = bootstrap(M, args.n_boot)
            results[metric][key] = {"acc": acc, "lo": lo, "hi": hi, "N": M.shape[0]}
            for j, (n, h) in enumerate(CONDITIONS):
                csv_rows.append(dict(model=key[0], domain=key[1], metric=metric, n=n, h=h, k=n + h,
                                     acc=round(acc[j], 4), ci_lo=round(lo[j], 4), ci_hi=round(hi[j], 4), N=M.shape[0]))

    import pandas as pd

    df = pd.DataFrame(csv_rows)
    df.to_csv(root / "results.csv", index=False)

    plot_main(results["strict"], root / "main_plot.png", "strict")
    plot_main(results["lenient"], root / "main_plot_lenient.png", "lenient")
    plot_baselines(results["strict"], root / "baselines_plot.png", "strict")
    plot_baselines(results["lenient"], root / "baselines_plot_lenient.png", "lenient")

    # target distributions (post-SFT test targets of the main model) + test-set mode reference
    tdist = {}
    for d in DOMAINS:
        rows = preds.get(("mixed", d))
        if not rows:
            continue
        tdist[d] = {}
        for k in sorted({r["k"] for r in rows}):
            # one target per (prompt, k)
            c = Counter(t for (pid, t) in {(r["prompt_id"], r["target"]) for r in rows if r["k"] == k})
            tot = sum(c.values())
            tdist[d][str(k)] = {"n": tot, "test_mode_acc": round(c.most_common(1)[0][1] / tot, 4),
                                "top10": [[w, cnt] for w, cnt in c.most_common(10)]}
    write_json(root / "target_dist.json", tdist)

    # leakage diagnostic: how often the target word is just the k-th word of the given text
    leak_lines = ["## Leakage check: target == k-th word of the given text (should be low)", "",
                  "| model | domain | overall | k=1 | k=13 |", "|---|---|---|---|---|"]
    test_split = {"wiki": "test_wiki", "stories": "test_stories"}
    for (m, d), rows in sorted(preds.items()):
        if m == "majority":
            continue
        sub = "prefix_free" if m == "prefix_free" else "mixed"
        obj = root / sub / f"object_{test_split[d]}_{m}.jsonl"
        if not obj.exists():
            continue
        para = {r["prompt_id"]: r["string"].split() for r in read_jsonl(obj)}
        hit = lambda r: len(para[r["prompt_id"]]) >= r["k"] and para[r["prompt_id"]][r["k"] - 1] == r["target"]
        uniq = {(r["prompt_id"], r["k"]): r for r in rows}.values()  # one target per (prompt, k)
        frac = lambda rs: f"{sum(map(hit, rs)) / max(1, len(rs)):.1%}"
        leak_lines.append(f"| {MODEL_LABELS[m]} | {d} | {frac(list(uniq))} | "
                          f"{frac([r for r in uniq if r['k'] == 1])} | {frac([r for r in uniq if r['k'] == 13])} |")
    print("\n".join(leak_lines))

    # summary.md
    lines = [f"# Results: {root}", "", *leak_lines, ""]
    for metric in ("strict", "lenient"):
        lines.append(f"## Exact-match accuracy ({metric}); rows = n, cols = h; 95% bootstrap CI over prompts")
        for (m, d), r in sorted(results[metric].items()):
            lines += ["", f"### {MODEL_LABELS[m]} — {DOMAINS[d]} (N={r['N']})", "", "| n \\ h | " + " | ".join(f"h={h}" for h in H_SET) + " |",
                      "|---|" + "---|" * len(H_SET)]
            for n in N_SET:
                cells = []
                for h in H_SET:
                    j = CONDITIONS.index((n, h))
                    cells.append(f"{r['acc'][j]:.3f} [{r['lo'][j]:.3f}, {r['hi'][j]:.3f}]")
                lines.append(f"| {n} | " + " | ".join(cells) + " |")
        lines.append("")
    for sub in ("mixed", "prefix_free"):
        for fname in ("retention.json", "train_info.json", "timings.json"):
            p = root / sub / fname
            if p.exists():
                lines += [f"## {sub}/{fname}", "", "```json", p.read_text().strip(), "```", ""]
    lines.append("Note: each model is evaluated on its *own* greedy test responses, so the retained "
                 "test prompts can differ slightly across models (see retention.json).")
    (root / "summary.md").write_text("\n".join(lines))
    print(df[df.metric == "strict"].pivot_table(index=["model", "domain", "n"], columns="h", values="acc").round(3).to_string())
    print(f"[analyze] wrote results.csv, summary.md, plots to {root}")


if __name__ == "__main__":
    main()
