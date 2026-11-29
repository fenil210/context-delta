"""Measure stock Qwen's exact prefix reuse after an edit."""

import argparse
import hashlib
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

from .cases import make_cases
from .run import MODEL, REVISION, digest, record_line


def common_prefix_length(old_tokens, new_tokens):
    for index, (old, new) in enumerate(zip(old_tokens, new_tokens)):
        if old != new:
            return index
    return min(len(old_tokens), len(new_tokens))


def run(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, __version__ as transformers_version

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=torch.float32,
        trust_remote_code=False, use_safetensors=True,
    ).eval()

    if args.output.exists():
        raise FileExistsError(args.output)
    starter = torch.tensor([tok.encode("Answer:", add_special_tokens=False)])

    def encode(case, arm):
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": case.prompt(arm)}], tokenize=True,
            add_generation_prompt=True, enable_thinking=False, return_tensors="pt",
        )
        return torch.cat((prompt, starter), dim=1)

    def cold(input_ids):
        return model(input_ids=input_ids, use_cache=True, logits_to_keep=1)

    cases = make_cases(args.seed, args.per_family, args.filler_records)
    rows = []
    with torch.inference_mode():
        cold(torch.tensor([[tok.eos_token_id]]))
        for case in cases:
            original = encode(case, "original")
            original_cache = cold(original).past_key_values
            for arm in ("updated", "correction"):
                edited = encode(case, arm)
                # Leave the last token uncached so the forward emits its logits.
                prefix = min(common_prefix_length(original[0].tolist(), edited[0].tolist()), edited.shape[1] - 1)

                def warm():
                    if not prefix:
                        return cold(edited)
                    # DynamicCache appends by replacing tensors, so the original is not mutated.
                    shared = tuple((k[..., :prefix, :], v[..., :prefix, :]) for k, v in original_cache)
                    cache = DynamicCache.from_legacy_cache(shared)
                    return model(
                        input_ids=edited[:, prefix:], past_key_values=cache,
                        use_cache=True, logits_to_keep=1,
                    )

                methods = [("fresh", lambda: cold(edited)), ("warm", warm)]
                if len(rows) // 2 % 2:
                    methods.reverse()
                outputs, timings = {}, {}
                for name, forward in methods:
                    start = time.perf_counter_ns()
                    outputs[name] = forward().logits[0, -1]
                    timings[name] = (time.perf_counter_ns() - start) / 1e6
                full_logits, replay_logits = outputs["fresh"], outputs["warm"]
                max_error = (full_logits - replay_logits).abs().max().item()
                torch.testing.assert_close(full_logits, replay_logits, atol=1e-3, rtol=1e-4)
                assert original_cache.get_seq_length() == original.shape[1]
                rows.append({
                    "case_id": case.case_id, "family": case.family, "arm": arm,
                    "fresh_tokens": edited.shape[1], "shared_prefix_tokens": prefix,
                    "replayed_tokens": edited.shape[1] - prefix,
                    "fresh_forward_ms": round(timings["fresh"], 3),
                    "warm_forward_ms": round(timings["warm"], 3),
                    "max_logit_error": max_error,
                })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        handle.write(record_line({
            "model": MODEL, "model_revision": REVISION, "torch": torch.__version__,
            "seed": args.seed, "per_family": args.per_family, "filler_records": args.filler_records,
            "threads": args.threads, "device": "cpu", "dtype": "float32",
            "transformers": transformers_version, "python": platform.python_version(),
            "machine": platform.machine(), "system": platform.system(),
            "answer_format": "completion-prefix",
            "case_sha256": digest([asdict(case) for case in cases]),
            "code_sha256": {
                name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in ("cases.py", "prefix.py", "run.py")
            },
        }))
        for row in rows:
            handle.write(record_line(row))
    print(json.dumps({"pairs": len(rows), "max_logit_error": max(row["max_logit_error"] for row in rows)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--per-family", type=int, default=2)
    parser.add_argument("--filler-records", type=int, default=28)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    run(args)


if __name__ == "__main__":
    main()
