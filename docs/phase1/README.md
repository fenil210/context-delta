# /workspace/research: Phase 0/1 of Fenil's small-LM architecture study
- phase0_resources.md: hardware, limits, cloud-VM notes, GitHub repo state, proposed repo layout
- lit_review.md: 2024–2026 primary literature (arXiv IDs checked via verify_arxiv.py)
- candidates.md: shortlist (C1 recommended, C2 runner-up, C3/C4) + rejected directions
- novelty_check.md: adversarial prior-art pass on C1
- prereg_draft.md: preregistration draft (Stage-0 gate + confirmatory plan), not frozen
- diag/ruler_diag.py: Stage-0 feasibility diagnostic (exploratory). Running in background via nohup;
  per-item JSONL in diag/ruler_*.jsonl, logs in logs/. Summarize: `python3 diag/summarize.py`.
  Resume after a restart: rerun the same command; it skips finished items.
  Command: venv/bin/python research/diag/ruler_diag.py --model <Qwen/Qwen3.5-0.8B|Qwen/Qwen3-0.6B> --lengths 2048,4096,8192 --n 40 --threads 4 --out research/diag/ruler_<model>.jsonl
- venv: /workspace/venv (torch 2.15 cpu, transformers 5.24.1)
