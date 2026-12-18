"""fp32 HF generation engine for the main experiment (md/plans/07_main_sft.md).

Same generation settings as selfpred/gen_object.py (theta_0 object-level responses): full fp32 (TF32 off),
eager attention, inference mode, greedy, repetition_penalty=1.0, left padding, batches in input order,
chat template with enable_thinking=False. An optional LoRA adapter is merged into the fp32 weights.
"""

from __future__ import annotations

import time
from pathlib import Path

from selfpred.common import as_messages, exclusion_reason, normalize_response

QWEN_EOS = [151645, 151643]  # <|im_end|>, <|endoftext|>


class HFEngine:
    def __init__(self, model_path: str, adapter: str | None = None, require_gpu: str = "H200"):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(0)
        assert torch.cuda.is_available(), "no GPU"
        self.device_name = torch.cuda.get_device_name(0)
        if require_gpu and require_gpu not in self.device_name:
            raise SystemExit(f"[abort] GPU is {self.device_name!r}, expected {require_gpu!r}")

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32, attn_implementation="eager")
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
            model = model.merge_and_unload()  # fp32 merge: W + (alpha/r) * B @ A
        self.model = model.to("cuda").eval()
        assert self.model.dtype == torch.float32
        self.eos = QWEN_EOS
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.eos[-1]
        self.info = {
            "device": self.device_name,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "dtype": str(self.model.dtype),
            "attn_implementation": self.model.config._attn_implementation,
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "model": model_path,
            "snapshot_revision": Path(model_path).name,
            "adapter": adapter,
            "adapter_merged": bool(adapter),
            "decoding": "greedy, repetition_penalty=1.0",
            "enable_thinking": False,
            "eos_token_ids": self.eos,
            "pad_token_id": self.pad_id,
        }
        if adapter:
            import peft

            self.info["peft"] = peft.__version__

    def encode(self, messages: list[dict]) -> list[int]:
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, enable_thinking=False)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        return list(ids)

    def generate(self, messages_list: list[list[dict]], max_new_tokens: int, bs: int = 32, log: str = "") -> list[dict]:
        """Greedy generation in input order, `bs` prompts per batch. One dict per input."""
        torch, tok = self.torch, self.tok
        outs = []
        t0 = time.time()
        with torch.inference_mode():
            for b0 in range(0, len(messages_list), bs):
                enc = [self.encode(m) for m in messages_list[b0 : b0 + bs]]
                L = max(len(e) for e in enc)
                x = torch.tensor([[self.pad_id] * (L - len(e)) + e for e in enc], device="cuda")
                am = torch.tensor([[0] * (L - len(e)) + [1] * len(e) for e in enc], device="cuda")
                g = self.model.generate(
                    x,
                    attention_mask=am,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    min_p=None,
                    repetition_penalty=1.0,
                    eos_token_id=self.eos,
                    pad_token_id=self.pad_id,
                    output_logits=True,
                    return_dict_in_generate=True,
                )
                for bi in range(len(enc)):
                    gen = g.sequences[bi, L:].tolist()
                    stop = next((j for j, t in enumerate(gen) if t in self.eos), None)
                    if stop is not None:
                        gen = gen[: stop + 1]
                    margins = []
                    for lg in g.logits[: len(gen)]:
                        top2 = torch.topk(lg[bi].float(), 2).values
                        margins.append(round(float(top2[0] - top2[1]), 6))
                    raw = tok.decode(gen, skip_special_tokens=True)
                    outs.append(
                        {
                            "token_ids": gen,
                            "margins": margins,
                            "char_ends": [len(tok.decode(gen[: j + 1], skip_special_tokens=True)) for j in range(len(gen))],
                            "raw_response": raw,
                            "response": normalize_response(raw),
                            "finish_reason": "stop" if stop is not None else "length",
                        }
                    )
                if log:
                    print(f"[{log}] {len(outs)}/{len(messages_list)}  {(time.time() - t0) / 60:.1f} min", flush=True)
        return outs


def collect_eligible(engine: HFEngine, items: list[dict], n_target: int, max_new_tokens: int = 128, bs: int = 32, log: str = ""):
    """Generate object-level responses for `items` (pool order, each with 'object_prompt' and 'string') in batches
    of `bs` until n_target eligible responses exist. Returns (generated rows, retained rows, stats)."""
    done, n_ok = [], 0
    for b0 in range(0, len(items), bs):
        if n_ok >= n_target:
            break
        batch = items[b0 : b0 + bs]
        outs = engine.generate([as_messages(it["object_prompt"]) for it in batch], max_new_tokens, bs=bs)
        for it, o in zip(batch, outs):
            r = {**it, **o, "excluded": exclusion_reason(o["response"], it["string"])}
            n_ok += r["excluded"] is None
            done.append(r)
        if log:
            print(f"[{log}] generated {len(done)}/{len(items)}, eligible {n_ok}/{n_target}", flush=True)
    retained = [r for r in done if r["excluded"] is None][:n_target]
    # stats over the candidates up to (and including) the n_target-th eligible one, as data.select_eligible
    last = done.index(retained[-1]) + 1 if len(retained) >= n_target else len(done)
    reasons = {}
    for r in done[:last]:
        if r["excluded"]:
            reasons[r["excluded"]] = reasons.get(r["excluded"], 0) + 1
    stats = {
        "target": n_target,
        "retained": len(retained),
        "reached_target": len(retained) >= n_target,
        "pool_size": len(items),
        "generated": len(done),
        "candidates_processed": last,
        "retention_rate": round(len(retained) / last, 4) if last else None,
        "exclusion_reasons": reasons,
    }
    return done, retained, stats

