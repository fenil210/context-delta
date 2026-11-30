#!/usr/bin/env python3
"""Time prefill and greedy decode, and record which GDN kernel ran."""

from __future__ import annotations

import json
import logging
import platform
import time
from pathlib import Path

import torch

from hybridmem.models.load import load_tokenizer_and_model
from hybridmem.paths import repo_root


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _time_prefill(model, n_tokens: int, vocab: int) -> float:
    # Stay in the ordinary text-id range. Qwen3.5 reserves image tokens.
    hi = min(vocab, 10000)
    ids = torch.randint(200, hi, (1, n_tokens))
    # A couple of warmup tokens so oneDNN kernels are not counted in the first long call only.
    with torch.inference_mode():
        t0 = time.perf_counter()
        model(input_ids=ids, use_cache=False)
        return time.perf_counter() - t0


def _time_generate(model, n_tokens: int, new_tokens: int, vocab: int) -> float:
    hi = min(vocab, 10000)
    ids = torch.randint(200, hi, (1, n_tokens))
    attn = torch.ones_like(ids)
    with torch.inference_mode():
        t0 = time.perf_counter()
        model.generate(input_ids=ids, attention_mask=attn, max_new_tokens=new_tokens, do_sample=False, use_cache=True)
        return time.perf_counter() - t0


def _gemm_tflops() -> float:
    n = 4096
    a = torch.randn(n, n, dtype=torch.bfloat16)
    b = torch.randn(n, n, dtype=torch.bfloat16)
    for _ in range(2):
        torch.matmul(a, b)
    t0 = time.perf_counter()
    iters = 3
    for _ in range(iters):
        torch.matmul(a, b)
    sec = (time.perf_counter() - t0) / iters
    flops = 2.0 * n * n * n
    return flops / sec / 1e12


def main() -> None:
    root = repo_root()
    torch.set_num_threads(4)
    handler = _Capture()
    logging.getLogger().addHandler(handler)
    logging.getLogger("transformers").addHandler(handler)
    tok, model, n_params = load_tokenizer_and_model(
        "Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"
    )
    vocab = int(getattr(model.config, "vocab_size", None) or tok.vocab_size)
    # text vocab lives on the text config for the multimodal wrapper
    text_cfg = getattr(model.config, "text_config", None)
    if text_cfg is not None and getattr(text_cfg, "vocab_size", None):
        vocab = int(text_cfg.vocab_size)
    # One short forward first so the fallback warning is emitted before timing.
    with torch.inference_mode():
        model(input_ids=torch.randint(200, 1000, (1, 32)))
    timings = []
    for n in (1024, 4096, 8192):
        sec = _time_prefill(model, n, vocab)
        timings.append({"kind": "prefill", "model": "qwen35-0.8b", "tokens": n, "sec": round(sec, 3), "tok_per_s": round(n / sec, 2)})
        print(timings[-1], flush=True)
    for new in (32, 128):
        sec = _time_generate(model, 4096, new, vocab)
        timings.append({"kind": "generate", "model": "qwen35-0.8b", "prompt_tokens": 4096, "new_tokens": new, "sec": round(sec, 3)})
        print(timings[-1], flush=True)
    # 16K only if 8K prefill was under a few minutes.
    eight = next(t for t in timings if t.get("tokens") == 8192)
    if eight["sec"] < 180:
        sec = _time_prefill(model, 16384, vocab)
        timings.append({"kind": "prefill", "model": "qwen35-0.8b", "tokens": 16384, "sec": round(sec, 3), "tok_per_s": round(16384 / sec, 2)})
        print(timings[-1], flush=True)
    del model
    gemm = _gemm_tflops()
    fla = None
    try:
        import fla as _fla  # type: ignore

        fla = getattr(_fla, "__file__", "imported")
    except Exception as exc:
        fla = f"import failed: {type(exc).__name__}: {exc}"
    causal = None
    try:
        import causal_conv1d  # type: ignore

        causal = getattr(causal_conv1d, "__file__", "imported")
    except Exception as exc:
        causal = f"import failed: {type(exc).__name__}: {exc}"
    warnings = [m for m in handler.messages if "fallback" in m.lower() or "flash" in m.lower() or "causal_conv" in m.lower()]
    cpuinfo = Path("/proc/cpuinfo").read_text(errors="replace")
    model_names = [line.split(":", 1)[1].strip() for line in cpuinfo.splitlines() if line.startswith("model name")]
    mem = Path("/proc/meminfo").read_text(errors="replace").splitlines()
    payload = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_model": model_names[0] if model_names else None,
        "cpu_count": len(model_names),
        "meminfo_head": mem[:5],
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "threads": torch.get_num_threads(),
        "bf16_gemm_tflops_4096": round(gemm, 3),
        "qwen35_0_8b_params": n_params,
        "fla": fla,
        "causal_conv1d": causal,
        "kernel_messages": warnings,
        "timings": timings,
    }
    out = root / "results" / "stage0" / "throughput.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    (root / "results" / "stage0" / "hardware.json").write_text(
        json.dumps({k: payload[k] for k in payload if k != "timings"}, indent=2) + "\n"
    )
    print(out)


if __name__ == "__main__":
    main()
