# Minimal reproduction — Normalization-Optimizer Coupling (arXiv 2604.01563)

"Does Your Optimizer Care How You Normalize?" — minimal proof-of-concept that
the **Derf** normalization layer suffers a large negative interaction with the
**Muon** optimizer: its perplexity gap to RMSNorm grows ~3× larger under Muon
than under AdamW, while **DyT** (bounded-normalizer control) shows no such
coupling.

## Run
```bash
bash run.sh          # full minimal 3x2 factorial -> EVAL.md
STEPS=400 bash run.sh  # quicker smoke run
```

## What it does
A small Llama-style decoder (dim 384, 6 layers, GQA, SwiGLU, RoPE) is trained on
a small real text corpus across the 3×2 factorial {RMSNorm, Derf, DyT} ×
{AdamW, Muon}, using the paper's LRs (AdamW 3e-4, Muon 0.02). It logs per-step
perplexity and per-layer α scalar trajectories, then computes the Derf gap-to-
RMSNorm under each optimizer and the interaction term, writing results to
`EVAL.md` and `.openresearch/artifacts/`.

Files: `model.py` (transformer + RMSNorm/Derf/DyT), `muon.py` (Muon optimizer),
`data.py` (tokenized corpus), `train.py` (one cell), `run.py` (factorial + EVAL.md).
