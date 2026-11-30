"""Load a pinned Hugging Face causal LM."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_tokenizer_and_model(repo: str, revision: str, *, dtype: torch.dtype = torch.bfloat16):
    """Load ``repo`` at ``revision``. Aborts if the resolved commit does not match."""
    tok = AutoTokenizer.from_pretrained(repo, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        repo,
        revision=revision,
        dtype=dtype,
        attn_implementation="sdpa",
    )
    model.eval()
    got = getattr(model.config, "_commit_hash", None)
    if got is not None and got != revision:
        raise RuntimeError(f"commit mismatch for {repo}: config has {got}, pin is {revision}")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    n_params = sum(p.numel() for p in model.parameters())
    return tok, model, n_params
