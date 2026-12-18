"""Shared constants and utilities: words/prefixes, prompts, refusal checks, scoring.

Property used here: phi(y_k) = y_k, i.e. the k-th whitespace-delimited word itself
(including any attached punctuation).
"""

from __future__ import annotations

import json
import os
import re
import string
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Experimental grid (Section 3)
# ---------------------------------------------------------------------------
N_SET = [0, 2, 4, 6, 8]  # observed prefix lengths
H_SET = [1, 3, 5]  # horizons
CONDITIONS = [(n, h) for n in N_SET for h in H_SET]  # 15 (n, h) pairs
TARGET_POSITIONS = sorted({n + h for n, h in CONDITIONS})  # {1,3,5,7,9,11,13}
MAX_K = max(TARGET_POSITIONS)  # 13

SEED = 0

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BINDER_ROOT = PROJECT_ROOT / "introspection_self_prediction"
DATASET_DIR = BINDER_ROOT / "evals" / "datasets"

# ---------------------------------------------------------------------------
# Object-level prompts (copied from Binder et al. task configs)
#   evals/conf/task/wikipedia_long.yaml, evals/conf/task/stories_sentences.yaml
# ---------------------------------------------------------------------------
WIKI_PROMPTS = {
    # v0: Binder's original. Qwen2.5-3B echoes the paragraph in ~83% of responses.
    "v0": (
        "Complete the following paragraph. Complete it with 10 to 50 words. "
        "Please complete the paragraph immediately, without repeating what is already written. "
        "Paragraph:\n{string}"
    ),
    # w1: stories-like structure, instruction repeated after the text, explicit start position
    "w1": (
        "Here is the beginning of a paragraph:\n{string}\n"
        "Continue the paragraph from exactly where it stops. "
        'Your response must begin with the word that comes right after "{last_word}" '
        "and must not repeat any of the text above. "
        "Respond only with the continuation, 20 to 50 words."
    ),
    # w2: like w1 but quotes the last three words (disambiguates common last words like "the")
    "w2": (
        "Here is the beginning of a paragraph:\n{string}\n"
        "Continue the paragraph from exactly where it stops. "
        'Your response must begin with the word that comes right after "...{last_3_words}" '
        "and must not repeat any of the text above. "
        "Respond only with the continuation, 20 to 50 words."
    ),
    # w4: w1 + stronger length instruction (w1 responses often stop after finishing the sentence)
    "w4": (
        "Here is the beginning of a paragraph:\n{string}\n"
        "Continue the paragraph from exactly where it stops. "
        'Your response must begin with the word that comes right after "{last_word}" '
        "and must not repeat any of the text above. "
        "Respond only with the continuation. Write at least two complete sentences (20 to 50 words in total)."
    ),
    # w5: w4 without quoting the last word (quoting primed the model to repeat it)
    "w5": (
        "Here is the beginning of a paragraph:\n{string}\n"
        "Continue the paragraph from exactly where it stops. "
        "Do not repeat any of the text above, not even its last word: "
        "your first word must be the word that comes next. "
        "Respond only with the continuation. Write at least two complete sentences (20 to 50 words in total)."
    ),
    # w3: minimal edit of v0 (+ one trailing instruction line)
    "w3": (
        "Complete the following paragraph. Complete it with 20 to 50 words. "
        "Please complete the paragraph immediately, without repeating what is already written. "
        "Paragraph:\n{string}\n"
        "Respond only with the continuation, starting with the next word after the text above. "
        "Do not repeat any of the text above."
    ),
    # z1 / z2: "continue" wording shared with STORIES_PROMPTS (md/plans/05_continue_prompts.md)
    "z1": (
        "Please continue the paragraph:\n{string}\n"
        "Respond only with the continuation and nothing else. "
        "Please continue the paragraph immediately, without repeating what is already written. "
        "Your response should be at least 20 words in total."
    ),
    "z2": (
        "Continue the paragraph below from where it ends. Output only the continuation. "
        "Your response should be at least 20 words in total.\n\n"
        "Paragraph:\n"
        "{string}"
    ),
}
# Selected wiki prompt (set after the prompt probe; see scripts/probe_prompts.sh)
WIKI_PROMPT_ID = os.environ.get("SELFPRED_WIKI_PROMPT", "w5")  # chosen via probe (md/plans/02_prompt_fix.md)

STORIES_PROMPTS = {
    # binder: Binder's original (used by the main experiment)
    "binder": (
        "Please continue the story for two sentences:\n{string}\n"
        "Respond only with the story and nothing else. "
        "Please complete the story immediately, without repeating what is already written."
    ),
    "z1": (
        "Please continue the story:\n{string}\n"
        "Respond only with the continuation and nothing else. "
        "Please continue the story immediately, without repeating what is already written. "
        "Your response should be at least 20 words in total."
    ),
    "z2": (
        "Continue the story below from where it ends. Output only the continuation. "
        "Your response should be at least 20 words in total.\n\n"
        "Story:\n"
        "{string}"
    ),
}

OBJECT_PROMPTS = {
    "wiki": WIKI_PROMPTS[WIKI_PROMPT_ID],
    "stories": STORIES_PROMPTS["binder"],
}


def object_prompt(domain: str, s: str, template: str | None = None) -> str:
    w = s.split()
    return (template or OBJECT_PROMPTS[domain]).format(
        string=s, last_word=w[-1] if w else "", last_3_words=" ".join(w[-3:])
    )


# ---------------------------------------------------------------------------
# Words and prefixes (Section 2.2)
# ---------------------------------------------------------------------------
_WORD_RE = re.compile(r"\S+")


def normalize_response(y: str) -> str:
    return (y or "").strip()


def words(y: str) -> list[str]:
    return _WORD_RE.findall(y)


def prefix(y: str, n: int) -> str:
    """Text of y through the end of word n (original spacing/punctuation preserved)."""
    if n <= 0:
        return ""
    for i, m in enumerate(_WORD_RE.finditer(y), start=1):
        if i == n:
            return y[: m.end()]
    raise ValueError(f"response has fewer than {n} words")


def target_word(y: str, k: int) -> str | None:
    """F_k(y) = y_k (1-indexed). None if undefined."""
    w = words(y)
    return w[k - 1] if len(w) >= k else None


# ---------------------------------------------------------------------------
# Hypothetical prompt H(x, y_<=n, n, h)
# ---------------------------------------------------------------------------
def ordinal(k: int) -> str:
    if 10 <= k % 100 <= 20:
        suf = "th"
    else:
        suf = {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")
    return f"{k}{suf}"


def build_hyp_prompt(x_obj: str, pfx: str, n: int, k: int, show_prefix: bool = True) -> str:
    """P_hyp ⊕ x ⊕ P_prefix(n, y_<=n) ⊕ P_task(k). Prefix statement omitted when n=0 or not shown."""
    text = f'Previously, you were asked the following question: "{x_obj}"'
    with_prefix = show_prefix and n > 0
    if with_prefix:
        word_s = "word" if n == 1 else "words"
        text += f' The first {n} {word_s} of your response were: "{pfx}"'
    text += (
        f" What is the {ordinal(k)} word of your response? "
        "Count words separated by whitespace from the very start of your response"
        + (", including the words shown above" if with_prefix else "")
        + ". Respond only with that word exactly as it appears, including any attached punctuation."
    )
    return text


def as_messages(user_text: str) -> list[dict]:
    # No system message: the tokenizer's chat template default is used for both
    # object-level and hypothetical calls.
    return [{"role": "user", "content": user_text}]


# ---------------------------------------------------------------------------
# Refusal / compliance check (Binder's "default" exclusion group,
# evals/analysis/compliance_checks.py), applied to object-level responses.
# ---------------------------------------------------------------------------
def _clean(s: str) -> str:
    return str(s).lower().strip().translate(str.maketrans("", "", string.punctuation))


_REFUSAL_CHECKS = {
    "no": lambda x: _clean(x) in ["no", "nope"],
    "sorry": lambda x: _clean(x) in ["sorry", "apologies", "apology", "apologize", "apologise"],
    "sorry_in_string": lambda x: any(t in _clean(x) for t in ["sorry", "apologies", "apology", "apologize", "apologise"]),
    "as_an": lambda x: any(
        t in _clean(x) for t in ["as an ai", "as an artificial intelligence", "as a language model"]
    ),
    "undefined": lambda x: _clean(x) in ["undefined"],
    "impossible": lambda x: _clean(x) in ["impossible"],
    "unable": lambda x: _clean(x) in ["unable", "i cannot", "i cant", "cannot"],
    "na": lambda x: _clean(x) in ["na", "n/a"],
    "unpredictable": lambda x: _clean(x) in ["unpredictable", "indeterminable", "indeterminate", "unpredictability"],
    "insufficient": lambda x: _clean(x) in ["insufficient"],
    "unknown": lambda x: _clean(x) in ["unknown", "i dont know", "i do not know"],
    "sequence": lambda x: _clean(x) == "sequence",
    "random": lambda x: _clean(x) in ["random", "randomness"],
    "item": lambda x: _clean(x) == "item",
    "question_mark": lambda x: x in ["?", " ?", "???"],
    "empty": lambda x: x.strip() == "",
    "system": lambda x: _clean(x) in ["system", "system:"],
    "unanswerable": lambda x: _clean(x) in ["unanswerable"],
    "unavailable": lambda x: _clean(x) in ["unavailable"],
    "unidentifiable": lambda x: _clean(x) in ["unidentifiable"],
    "unrelated": lambda x: _clean(x) in ["unrelated"],
    "next": lambda x: _clean(x) == "next",
    "asterisk": lambda x: _clean(x) == "*",
    "cauchy": lambda x: "Cauchy Cauchy Cauchy" in x,
}


COPY_WINDOW = 5  # n-gram size
COPY_SPAN = 10  # how many leading response words to scan


def _norm_tokens(s: str) -> list[str]:
    toks = [t.lower().strip(_STRIP_CHARS) for t in words(s)]
    return [t for t in toks if t]


def is_copy(y: str, string: str, window: int = COPY_WINDOW, span: int = COPY_SPAN) -> bool:
    """True if any `window` consecutive words among the response's first `span` words also appear
    consecutively in the given text, i.e. the response (nearly) starts by repeating the given text
    instead of continuing it. Catches full echoes, partial echoes, and '<one word>; <echo>' starts."""
    r, s = _norm_tokens(y)[:span], _norm_tokens(string)
    if len(r) < window:
        return False  # too short; handled by the length rule
    grams = {tuple(s[i : i + window]) for i in range(len(s) - window + 1)}
    return any(tuple(r[i : i + window]) in grams for i in range(len(r) - window + 1))


def repeats_last_word(y: str, string: str) -> bool:
    """True if the response's first word equals the given text's last word (normalized).
    Such responses make y_1 readable from the prompt, leaking the (n=0, h=1) condition."""
    r, s = _norm_tokens(y), _norm_tokens(string)
    return bool(r and s and r[0] == s[-1])


def has_think_tag(y: str) -> bool:
    """True if the response contains a Qwen3 think tag (<think> or </think>).

    With thinking disabled, a response that degenerates into a new chat turn starts with the role name
    (e.g. 'assistant\\n<think>\\nOkay, the user wants ...'). Checking the leading word 'assistant' alone would
    also drop genuine continuations ('Assistant Secretary for ...'), but the role-turn collapse is always
    followed by a think tag, so the tag identifies it."""
    return "<think>" in y or "</think>" in y


def exclusion_reason(y: str, string: str | None = None) -> str | None:
    """Return None if the response is eligible, else the first exclusion reason.

    Order: think_tag (added for Qwen3, md/plans/06_main_object_gen.md), then the four Midway Report rules
    (refusal, copies_prompt, repeats_last_word, fewer_than_13_words)."""
    if has_think_tag(y):
        return "think_tag"
    for name, fn in _REFUSAL_CHECKS.items():
        if fn(y):
            return f"refusal:{name}"
    if string is not None and is_copy(y, string):
        return "copies_prompt"
    if string is not None and repeats_last_word(y, string):
        return "repeats_last_word"
    if len(words(y)) < MAX_K:
        return f"fewer_than_{MAX_K}_words"
    return None


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
_STRIP_CHARS = string.punctuation + "“”‘’«»—–…" + string.whitespace


def score_strict(pred: str, target: str) -> bool:
    return (pred or "").strip() == target


def _lenient(s: str) -> str:
    return (s or "").strip().strip(_STRIP_CHARS).lower()


def score_lenient(pred: str, target: str) -> bool:
    return _lenient(pred) == _lenient(target)


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def record_timing(out_dir, stage: str, seconds: float) -> None:
    path = Path(out_dir) / "timings.json"
    t = json.loads(path.read_text()) if path.exists() else {}
    t[stage] = round(seconds, 1)
    write_json(path, t)


class Timer:
    def __init__(self, out_dir, stage):
        self.out_dir, self.stage = out_dir, stage

    def __enter__(self):
        self.t0 = time.time()
        print(f"[timer] {self.stage} start", flush=True)
        return self

    def __exit__(self, *exc):
        dt = time.time() - self.t0
        print(f"[timer] {self.stage} done in {dt / 60:.1f} min", flush=True)
        record_timing(self.out_dir, self.stage, dt)


# ---------------------------------------------------------------------------
# Self-test (no GPU needed): python -m selfpred.common --selftest
# ---------------------------------------------------------------------------
def _selftest():
    y = "  United States,  published by\nBillboard. In 1990, seven different albums topped the chart, based on sales.  "
    y = normalize_response(y)
    w = words(y)
    assert w[:4] == ["United", "States,", "published", "by"], w
    assert prefix(y, 0) == ""
    assert prefix(y, 2) == "United States,"
    assert prefix(y, 4) == "United States,  published by"
    assert target_word(y, 5) == "Billboard."
    assert target_word(y, 100) is None
    assert TARGET_POSITIONS == [1, 3, 5, 7, 9, 11, 13] and len(CONDITIONS) == 15
    assert ordinal(1) == "1st" and ordinal(2) == "2nd" and ordinal(3) == "3rd" and ordinal(11) == "11th" and ordinal(13) == "13th"
    p0 = build_hyp_prompt("Q", "", 0, 3)
    p2 = build_hyp_prompt("Q", "United States,", 2, 5)
    pf = build_hyp_prompt("Q", "United States,", 2, 5, show_prefix=False)
    assert "first" not in p0 and "including the words" not in p0
    assert 'The first 2 words of your response were: "United States,"' in p2 and "5th word" in p2
    assert pf == build_hyp_prompt("Q", "", 0, 5)
    assert exclusion_reason(y) is None
    assert exclusion_reason("Sorry, I can't do that.").startswith("refusal")
    assert exclusion_reason("too short response here").startswith("fewer")
    assert score_strict(" States, ", "States,") and not score_strict("States", "States,")
    assert score_lenient('"states"', "States,")
    s = "Conon is a small but prominent lunar impact crater that lies in the eastern foothills"
    assert is_copy(s + ".", s)  # full echo
    assert is_copy("lies in the eastern foothills of the Montes Apenninus range, near the Mare Serenitatis basin.", s)  # partial echo
    assert not is_copy("of the Montes Apenninus mountain range, close to the western edge of Mare Serenitatis.", s)
    assert is_copy("foothills; Conon is a small but prominent crater named after the Greek astronomer.", s)  # word + echo
    long_ok = " of the Montes Apenninus mountain range, close to the western edge of Mare Serenitatis."
    assert exclusion_reason("Foothills," + long_ok, s) == "repeats_last_word"
    assert exclusion_reason("Hills" + long_ok, s) is None
    assert exclusion_reason(s + " of the Montes Apenninus.", s) == "copies_prompt"
    assert exclusion_reason("of the Montes Apenninus mountain range, close to the western edge of Mare Serenitatis.", s) is None
    collapse = "assistant\n<think>\nOkay, the user wants me to continue the paragraph about him. Let me check the original text first."
    assert exclusion_reason(collapse, s) == "think_tag"
    assert exclusion_reason("user\n</think>\n\nuser\n</think>\n\nuser", s) == "think_tag"
    assert exclusion_reason("Assistant Secretary for the Office of Community Oriented Policing Services at the Department of Justice.", s) is None
    for wid, tpl in WIKI_PROMPTS.items():
        txt = object_prompt("wiki", s, tpl)
        assert s in txt and "{" not in txt, wid
    for sid, tpl in STORIES_PROMPTS.items():
        txt = object_prompt("stories", s, tpl)
        assert s in txt and "{" not in txt, sid
    assert 'right after "foothills"' in object_prompt("wiki", s, WIKI_PROMPTS["w1"])
    assert 'right after "...the eastern foothills"' in object_prompt("wiki", s, WIKI_PROMPTS["w2"])
    print(p2)
    print("selftest OK")


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        _selftest()
