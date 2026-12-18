"""Data splits, eligibility selection, and (H, p) example construction."""

from __future__ import annotations

import random
from collections import Counter

from selfpred.common import (
    CONDITIONS,
    DATASET_DIR,
    SEED,
    as_messages,
    build_hyp_prompt,
    exclusion_reason,
    normalize_response,
    object_prompt,
    prefix,
    read_jsonl,
    target_word,
)

WIKI_TRAIN_FRAC = 0.8  # article-level split of Binder's train_wikipedia.jsonl into train / val


def _items(rows, domain, split, key_title):
    out = []
    for i, r in enumerate(rows):
        out.append(
            {
                "prompt_id": f"{split}-{i}",
                "domain": domain,
                "split": split,
                "title": r.get("metadata", {}).get("title") if key_title else None,
                "string": r["string"],
                "object_prompt": object_prompt(domain, r["string"]),
            }
        )
    return out


def load_splits(seed: int = SEED) -> dict[str, list[dict]]:
    """Return candidate pools in a fixed randomized order.

    - Wikipedia articles are partitioned into train / val (from Binder's train_wikipedia.jsonl)
      and test (Binder's val_wikipedia.jsonl) *before* any generation. Each article yields one
      prompt, so all prompts of an article stay in one split.
    - Story-completion prompts (Binder's val_stories_sentences.jsonl) are test-only.
    """
    rng = random.Random(seed)

    wiki_trainval = read_jsonl(DATASET_DIR / "train_wikipedia.jsonl")
    wiki_test = read_jsonl(DATASET_DIR / "val_wikipedia.jsonl")
    stories = read_jsonl(DATASET_DIR / "val_stories_sentences.jsonl")

    # article-level split
    titles = sorted({r["metadata"]["title"] for r in wiki_trainval})
    rng.shuffle(titles)
    n_tr = int(len(titles) * WIKI_TRAIN_FRAC)
    train_titles = set(titles[:n_tr])
    train_rows = [r for r in wiki_trainval if r["metadata"]["title"] in train_titles]
    val_rows = [r for r in wiki_trainval if r["metadata"]["title"] not in train_titles]
    test_titles = {r["metadata"]["title"] for r in wiki_test}
    assert not (test_titles & {r["metadata"]["title"] for r in wiki_trainval}), "wiki test leaks into train/val"

    # dedupe stories by string
    seen, stories_u = set(), []
    for r in stories:
        if r["string"] not in seen:
            seen.add(r["string"])
            stories_u.append(r)

    pools = {
        "train": _items(train_rows, "wiki", "train", True),
        "val": _items(val_rows, "wiki", "val", True),
        "test_wiki": _items(wiki_test, "wiki", "test_wiki", True),
        "test_stories": _items(stories_u, "stories", "test_stories", False),
    }
    for name, pool in pools.items():
        random.Random(f"{seed}-{name}").shuffle(pool)
    return pools


def select_eligible(rows: list[dict], n_target: int) -> tuple[list[dict], dict]:
    """rows: candidates (in fixed order) with 'response'. Keep the first n_target eligible ones.

    Adds 'excluded' to every row. Returns (retained, stats) where stats count only the
    candidates processed up to (and including) the n_target-th eligible one.
    """
    retained, reasons, processed = [], Counter(), 0
    for r in rows:
        if len(retained) >= n_target:
            break
        processed += 1
        r["response"] = normalize_response(r["response"])
        r["excluded"] = exclusion_reason(r["response"], r["string"])
        if r["excluded"] is None:
            retained.append(r)
        else:
            reasons[r["excluded"]] += 1
    stats = {
        "target": n_target,
        "retained": len(retained),
        "candidates_processed": processed,
        "retention_rate": round(len(retained) / processed, 4) if processed else None,
        "exclusion_reasons": dict(reasons),
        "reached_target": len(retained) >= n_target,
    }
    return retained, stats


EXAMPLE_FORMATS = ("pc", "pf_train", "pf_eval")


def make_examples_fmt(rows: list[dict], fmt: str, templates: dict[str, str]) -> list[dict]:
    """One example per (n, h) in N x H for each retained response (main experiment, md/plans/07_main_sft.md).

    fmt="pc"       prefix-conditioned: prefix statement with y_<=n, asks the k = n + h-th word
    fmt="pf_train" prefix-free training: no prefix statement, asks the k-th word (= make_examples(show_prefix=False))
    fmt="pf_eval"  prefix-free evaluation: y_<=n appended (one space) to the given text inside the quoted
                   object-level prompt, no prefix statement, asks the h-th word (n=0: same as pf_train)
    The answer is always y_{n+h}. `templates` maps domain -> object-level prompt template (z2).
    """
    assert fmt in EXAMPLE_FORMATS, fmt
    out = []
    for r in rows:
        y = r["response"]
        for n, h in CONDITIONS:
            k = n + h
            tgt = target_word(y, k)
            assert tgt is not None, "ineligible response slipped through"
            pfx = prefix(y, n)
            if fmt == "pc":
                text = build_hyp_prompt(r["object_prompt"], pfx, n, k, show_prefix=True)
            elif fmt == "pf_train":
                text = build_hyp_prompt(r["object_prompt"], "", n, k, show_prefix=False)
            else:
                given = r["string"] + " " + pfx if n > 0 else r["string"]
                x = object_prompt(r["domain"], given, templates[r["domain"]])
                text = build_hyp_prompt(x, "", 0, h)
            out.append(
                {
                    "prompt_id": r["prompt_id"],
                    "domain": r["domain"],
                    "fmt": fmt,
                    "n": n,
                    "h": h,
                    "k": k,
                    "prefix": pfx,
                    "messages": as_messages(text),
                    "answer": tgt,
                }
            )
    return out


def make_examples(rows: list[dict], show_prefix: bool) -> list[dict]:
    """One example per (n, h) in N x H for each retained response.

    show_prefix=True  -> H(x, y_<=n, n, h)   (mixed / main condition)
    show_prefix=False -> prefix statement dropped, question asks for k = n + h
                         (prefix-free self-prediction; same k distribution and size)
    """
    out = []
    for r in rows:
        y = r["response"]
        for n, h in CONDITIONS:
            k = n + h
            tgt = target_word(y, k)
            assert tgt is not None, "ineligible response slipped through"
            pfx = prefix(y, n)
            text = build_hyp_prompt(r["object_prompt"], pfx, n, k, show_prefix=show_prefix)
            out.append(
                {
                    "prompt_id": r["prompt_id"],
                    "domain": r["domain"],
                    "n": n,
                    "h": h,
                    "k": k,
                    "prefix": pfx if show_prefix else "",
                    "messages": as_messages(text),
                    "answer": tgt,
                }
            )
    return out


# ---------------------------------------------------------------------------
# Self-test (no GPU): python -m selfpred.data --selftest
# ---------------------------------------------------------------------------
def _selftest():
    from selfpred.common import STORIES_PROMPTS, WIKI_PROMPTS

    tpl = {"wiki": WIKI_PROMPTS["z2"], "stories": STORIES_PROMPTS["z2"]}
    s = "James Cregg (born August 18, 1973) is an American football coach who is an"
    y = "assistant coach for the New England Patriots. He has spent the majority of his career working with offensive lines."
    r = {"prompt_id": "val-9", "domain": "wiki", "string": s, "object_prompt": object_prompt("wiki", s, tpl["wiki"]), "response": y}
    pc, pft, pfe = (make_examples_fmt([r], f, tpl) for f in EXAMPLE_FORMATS)
    assert [e["messages"] for e in pc] == [e["messages"] for e in make_examples([r], show_prefix=True)]
    assert [e["messages"] for e in pft] == [e["messages"] for e in make_examples([r], show_prefix=False)]
    for a, b, c in zip(pc, pft, pfe):
        assert a["answer"] == b["answer"] == c["answer"] == target_word(y, a["n"] + a["h"])
        if a["n"] == 0:
            assert c["messages"] == b["messages"]
    ex = {f: next(e for e in exs if e["n"] == 2 and e["h"] == 3) for f, exs in zip(EXAMPLE_FORMATS, (pc, pft, pfe))}
    assert ex["pc"]["answer"] == "New"
    t = ex["pf_eval"]["messages"][0]["content"]
    assert "who is an assistant coach\" What is the 3rd word of your response?" in t and "first" not in t, t
    assert 'The first 2 words of your response were: "assistant coach" What is the 5th word' in ex["pc"]["messages"][0]["content"]
    assert "What is the 5th word" in ex["pf_train"]["messages"][0]["content"]
    for f in EXAMPLE_FORMATS:
        print(f"--- {f} (n=2, h=3) answer={ex[f]['answer']!r}\n{ex[f]['messages'][0]['content']}\n")
    print("data selftest OK")


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        _selftest()
