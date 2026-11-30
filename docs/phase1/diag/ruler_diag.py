"""Cheap feasibility diagnostic: RULER-style synthetic retrieval tasks (NIAH single/multikey/multivalue,
variable tracking) on small Qwen models, CPU. Seeded, logs per-item JSONL. Not a paper result."""
import argparse, json, random, time, re, os, sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "

def rand_word(rng):
    syl = ["ka","lo","mi","ra","tu","ne","shi","vo","be","za","po","li","de","fu","ga"]
    return "".join(rng.choice(syl) for _ in range(3))

def build(task, ctx_tokens, tok, rng):
    # build needles
    if task == "niah_single":
        k = rand_word(rng); v = str(rng.randint(1000000, 9999999))
        needles = [f"One of the special magic numbers for {k} is: {v}. "]
        q = f"What is the special magic number for {k} mentioned in the provided text?"
        ans_prefix = f"The special magic number for {k} mentioned in the provided text is"
        gold = [v]
    elif task == "niah_multikey":
        keys = [rand_word(rng) for _ in range(4)]; vals = [str(rng.randint(1000000, 9999999)) for _ in keys]
        needles = [f"One of the special magic numbers for {k} is: {v}. " for k, v in zip(keys, vals)]
        k = keys[0]; gold = [vals[0]]
        q = f"What is the special magic number for {k} mentioned in the provided text?"
        ans_prefix = f"The special magic number for {k} mentioned in the provided text is"
    elif task == "niah_multivalue":
        k = rand_word(rng); vals = [str(rng.randint(1000000, 9999999)) for _ in range(4)]
        needles = [f"One of the special magic numbers for {k} is: {v}. " for v in vals]
        gold = vals
        q = f"What are all the special magic numbers for {k} mentioned in the provided text?"
        ans_prefix = f"The special magic numbers for {k} mentioned in the provided text are"
    elif task.startswith("vt"):
        hops = int(task[2:])
        names = ["".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(5)) for _ in range(hops + 1)]
        v = str(rng.randint(10000, 99999))
        needles = [f"VAR {names[0]} = {v}. "] + [f"VAR {names[i+1]} = VAR {names[i]}. " for i in range(hops)]
        gold = names
        q = f"Find all variables that are assigned the value {v} in the text above."
        ans_prefix = f"Answer: According to the chain(s) of variable assignment in the text above, {len(names)} variables are assigned the value {v}, they are:"
    else:
        raise ValueError(task)
    head = "Some special magic numbers or variables are hidden within the following text. Make sure to memorize them.\n"
    tail = f"\nWhat are the special items? {q}\n{ans_prefix}"
    budget = ctx_tokens - len(tok(head + tail + "".join(needles)).input_ids)
    n_noise = max(1, budget // len(tok(NOISE).input_ids))
    chunks = [NOISE] * n_noise
    # insert needles at random depths, keep order for vt
    pos = sorted(rng.sample(range(n_noise), len(needles)))
    if not task.startswith("vt"):
        rng.shuffle(needles)
    for p, nd in sorted(zip(pos, needles), reverse=True):
        chunks.insert(p, nd)
    return head + "".join(chunks) + tail, gold

def score(task, out, gold):
    if task == "niah_single" or task == "niah_multikey":
        return float(gold[0] in out)
    return sum(g in out for g in gold) / len(gold)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--tasks", default="niah_single,niah_multikey,niah_multivalue,vt1,vt3")
    ap.add_argument("--lengths", default="2048,4096"); ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16); model.eval()
    print("loaded", a.model, sum(p.numel() for p in model.parameters())/1e6, "M params", flush=True)
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out): r = json.loads(l); done.add((r["task"], r["len"], r["i"]))
    f = open(a.out, "a")
    for L in map(int, a.lengths.split(",")):
        for task in a.tasks.split(","):
            rng = random.Random(f"{a.seed}-{task}-{L}")
            for i in range(a.n):
                prompt, gold = build(task, L, tok, rng)
                if (task, L, i) in done: continue
                ids = tok(prompt, return_tensors="pt").input_ids
                t0 = time.time()
                with torch.no_grad():
                    o = model.generate(ids, max_new_tokens=40 if task in ("niah_multivalue",) or task.startswith("vt") else 16, do_sample=False)
                txt = tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True)
                s = score(task, txt, gold)
                rec = dict(model=a.model, task=task, len=L, i=i, ntok=ids.shape[1], score=s, out=txt, gold=gold, sec=round(time.time()-t0, 2))
                f.write(json.dumps(rec) + "\n"); f.flush()
                print(task, L, i, s, rec["sec"], repr(txt[:60]), flush=True)
main()
