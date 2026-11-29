import argparse
import hashlib
import platform
import random
import time
from pathlib import Path

from .run import MODEL, REVISION, digest, initialize_run, read_trials, record_line

MODELS = {
    "0.6": (MODEL, REVISION, "float32"),
    "1.7": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", "bfloat16"),
}


def cases():
    rng = random.Random(846202)
    letters = "ABCD"
    for i in range(16):
        shops = rng.sample(["Iris", "Plum", "Rose", "Lily", "Pine", "Alder", "Flax", "Fern"], 4)
        codes = rng.sample(["Orion", "Lyra", "Draco", "Cygnus", "Hydra", "Lupus", "Ara", "Carina"], 4)
        fees = rng.sample([12, 19, 27, 33, 42, 56, 64, 71], 4)
        target = i % 4
        correct = letters[(i // 4 + target) % 4]
        options = [v for v in fees if v != fees[target]]
        rng.shuffle(options)
        options.insert(letters.index(correct), fees[target])
        fee_rows = list(zip(codes, fees))
        code_rows = list(zip(shops, codes))
        rng.shuffle(fee_rows)
        rng.shuffle(code_rows)
        section = "\n".join(f"Plan {code} costs {fee} credits." for code, fee in fee_rows)
        assignments = "\n".join(f"The {shop} shop uses plan {code}." for shop, code in code_rows)
        filler = "\n".join(f"Archive note {n}: Carton {n + 73} contains spare labels." for n in range(18))
        for layout in ("direct", "adjacent", "distant"):
            if layout == "direct":
                document = "\n".join(f"The {code} plan costs {fee} credits." for code, fee in fee_rows)
                question = f"How much does the {codes[target]} plan cost?"
            else:
                gap = filler + "\n\n" if layout == "distant" else ""
                document = f"Plan fees\n{section}\n\n{gap}Shop assignments\n{assignments}"
                question = f"How much does the {shops[target]} shop's plan cost?"
            choices = "\n".join(f"{letter}. {fee} credits" for letter, fee in zip(letters, options))
            prompt = (
                "Answer the question using the records below. Reply with one option letter.\n\n"
                f"{document}\n\n{question}\n{choices}"
            )
            yield {"case_id": f"{i:02d}", "arm": layout, "prompt": prompt, "gold": correct}


def run(size, output):
    import torch
    import transformers

    model_id, revision, dtype = MODELS[size]
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    examples = list(cases())
    manifest = {
        "experiment": "clean-reader-qualification",
        "model": model_id,
        "model_revision": revision,
        "dtype": dtype,
        "threads": 4,
        "case_sha256": digest(examples),
        "code_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("qualify.py", "run.py")
        },
        "python": platform.python_version(),
        "machine": platform.machine(),
        "system": platform.system(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    expected = {(case["case_id"], case["arm"]) for case in examples}
    path = initialize_run(output, manifest)
    trials = read_trials(path, expected)
    if len(trials) < len(expected):
        tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, trust_remote_code=False,
            use_safetensors=True, torch_dtype=getattr(torch, dtype),
        ).eval()
        starter = tokenizer.encode("Answer:", add_special_tokens=False)
        labels = [tokenizer.encode(" " + letter, add_special_tokens=False) for letter in "ABCD"]
        if any(len(label) != 1 for label in labels) or len({tuple(label) for label in labels}) != 4:
            raise ValueError("Expected one distinct token per answer letter.")
        indices = [label[0] for label in labels]
        with torch.inference_mode(), path.open("a", buffering=1) as handle:
            for case in examples:
                key = case["case_id"], case["arm"]
                if key in trials:
                    continue
                prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": case["prompt"]}],
                    tokenize=True, add_generation_prompt=True, enable_thinking=False,
                )
                inputs = torch.tensor([prompt + starter])
                start = time.perf_counter_ns()
                logits = model(input_ids=inputs, logits_to_keep=1).logits[0, -1, indices]
                row = {
                    "case_id": key[0], "arm": key[1], "gold": case["gold"],
                    "answer": "ABCD"[int(logits.argmax())], "choice_logits": logits.float().tolist(),
                    "prompt_tokens": inputs.shape[1], "forward_ms": (time.perf_counter_ns() - start) / 1e6,
                }
                handle.write(record_line(row))
                trials[key] = row
    for arm in ("direct", "adjacent", "distant"):
        rows = [row for row in trials.values() if row["arm"] == arm]
        print(f"{arm}: {sum(row['answer'] == row['gold'] for row in rows)}/{len(rows)}")


def main():
    parser = argparse.ArgumentParser(description="Check clean two-hop reasoning before evaluating edits.")
    parser.add_argument("--model-size", choices=MODELS, default="0.6")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.model_size, args.output)


if __name__ == "__main__":
    main()
