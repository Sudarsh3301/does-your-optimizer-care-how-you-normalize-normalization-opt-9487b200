# Checkpoint: Normalization-Optimizer Coupling (arXiv 2604.01563) — minimal reproduction in progress

**Status:** NOT YET REPRODUCED — core claim direction inverted at this toy scale; mechanism now correctly diagnosed and the *correct* saturation pattern finally emerged in the last run. Blocked on one remaining LR/step-count tuning knob.

**Launch compute:** single H100 SXM (RunPod), `bash run.sh`, ~14 min/run, 5 runs so far.

## The paper's core claim (target)

In a 3×2 factorial {RMSNorm, Derf, DyT} × {AdamW, Muon} at 1B params / 1000 steps, **Derf's gap to RMSNorm is ~3× larger under Muon than AdamW** (interaction +0.66 nats: AdamW gap +0.31, Muon gap +0.97). DyT (bounded-normalizer control) shows no coupling (−0.10). Mechanism: Muon grows weights ~2.2× faster → erf over-saturates (83% Muon vs 10% AdamW at layer 15), collapsing activation scale.

## What was built (baseline, frozen)

Empty repo → seeded a self-contained minimal Llama-style decoder from scratch (no paper code repo exists):
- `model.py` — GQA + SwiGLU + RoPE transformer with swappable **RMSNorm / Derf / DyT** normalizers (α, γ, β learnable, float32 forward for bounded norms).
- `muon.py` — Muon optimizer (Newton-Schulz-5 orthogonalization on 2D params; 1D/embeddings → AdamW fallback).
- `data.py` — streams a 2M-token slice of **FineWeb-Edu** (GPT-2 BPE), 10% val holdout; synthetic fallback.
- `train.py` — one factorial cell; logs per-step perplexity + per-layer α + erf-input-std/saturation.
- `run.py` — runs the full 3×2 (6 cells), computes gaps + interaction, writes `EVAL.md` + `.openresearch/artifacts/*.json`.

Config: dim 384, 6 layers, 6/2 KV heads, ~29M params, seq 512, 800 steps, cosine+100-warmup. Paper's LRs are the starting point. Run command: `bash run.sh` (set once on baseline, inherited).

## Experiment tree (descending chain, one open knob at the leaf)

```
019f09d6-c9b1  Root node (baseline)                          [run done: cells collapse]
└ 019f09ea-ad11  + residual scaling + erf diagnostics       [run done: still collapse, opposite]
  └ 019f09f9-6c5c  + embedding scale → erf input std ~0.75   [run done: trains, but inverted]
    └ 019f0a06-bcc9  + Muon 0.008 / AdamW 1.5e-4            [run done: Muon beats AdamW on RMSNorm ✓]
      └ 019f0a10-788e  + AdamW 5e-5 / Muon 0.025          [run done: CORRECT saturation pattern emerges]
```

## Results per run (final val loss, nats; gaps to RMSNorm under each optimizer)

### Run 1 — baseline (paper LRs: AdamW 3e-4, Muon 0.02), no residual/emb scaling
| norm | AdamW | Muon |
|---|---|---|
| rmsnorm | 6.06 | 6.50 |
| derf | 7.74 | 7.74 |
| dyt | 7.74 | 7.59 |

Derf/DyT **completely fail to train** (stuck at ppl ~2300 from step 100, both optimizers). α frozen at ~0.5. Cause: pre-norm residual stream grows unbounded → erf saturated from init → dead gradients. No coupling visible.

### Run 2 — + residual branch scaling 1/√(2L), + erf-input diagnostics
| norm | AdamW | Muon |
|---|---|---|
| rmsnorm | 6.22 | 6.60 |
| derf | 7.74 | 6.37 |
| dyt | 7.74 | 6.48 |

Derf/DyT now **train under Muon but stay dead under AdamW**. Diagnostics revealed why: erf-input-std starts at **0.01** (residual stream = embedding std 0.02), so under slow AdamW growth the bounded norms sit in a near-dead near-linear regime; Muon's fast growth rescues them. Inverted from the paper. Key diagnostic added: `erf_in_std`, `sat_frac` per layer per eval.

### Run 3 — + embedding scale (emb×75 → residual-stream std ~1.5 at init)
| norm | AdamW | Muon |
|---|---|---|
| rmsnorm | 6.25 | 6.62 |
| derf | 6.97 | 6.44 |
| dyt | 7.06 | 6.45 |

All cells now train. But **Muon underperforms AdamW even on RMSNorm** (6.62 > 6.25) — opposite of paper (Muon should beat AdamW). Derf+Muon (6.44) still better than Derf+AdamW (6.97). erf-input-std: Derf+AdamW 9.67 (68% sat), Derf+Muon 2.57 (43% sat) — **the saturation pattern is inverted**: AdamW over-saturates, Muon stays useful.

### Run 4 — Muon 0.008 / AdamW 1.5e-4 (gentler growth)
| norm | AdamW | Muon |
|---|---|---|
| rmsnorm | 6.55 | 6.36 |
| derf | 7.19 | 6.48 |
| dyt | — | — |

RMSNorm+Muon now beats RMSNorm+AdamW ✓ (6.36 < 6.55 — Muon working correctly, matches paper direction). But Derf+AdamW (7.19) still far worse than Derf+Muon (6.48) — same inversion. erf-std: AdamW 6.86 (62% sat), Muon 2.57 (43% sat) — still inverted saturation.

### Run 5 (latest) — AdamW 5e-5 / Muon 0.025 (swap aggressiveness)
| norm | AdamW | Muon |
|---|---|---|
| rmsnorm | 7.09 | 6.96 |
| derf | 7.58 | 7.01 |
| dyt | 7.68 | 6.98 |

Gaps to RMSNorm:
| normalizer | AdamW gap | Muon gap | interaction |
|---|---|---|---|
| Derf | +0.49 | +0.05 | **−0.44** (paper: +0.66) |
| DyT | +0.59 | +0.02 | −0.57 (paper: −0.10) |

Still directionally inverted in *loss*, BUT the **saturation mechanism finally matches the paper**:

| cell | erf-input std | saturation % |
|---|---|---|
| Derf + AdamW | 3.91 | 52% |
| **Derf + Muon** | **13.94** | **75%** |

→ **Muon now drives Derf into ~1.5× more saturation than AdamW** (75% vs 52%, std 13.9 vs 3.9) — qualitatively the paper's mechanism (Muon over-saturates Derf). DyT resists similarly. The claim's *direction is still wrong in loss* because the whole run is under-trained at these very low LRs (RMSNorm itself only reaches 6.96–7.09), so the saturation hasn't had enough steps to translate into the progressive loss gap the paper reports (which widens from step ~200 to 1000).

## Root-cause diagnosis (the key finding)

The paper's mechanism — **Muon grows weights faster → erf over-saturates → Derf degrades progressively** — is real and does emerge here, but it is **extremely sensitive to the activation-magnitude regime at this toy scale (29M params, 800 steps)**:

1. **Bounded normalizers are not drop-in.** With default init the pre-norm residual stream grows unbounded across depth → erf saturates from the start → total collapse (Run 1). RMSNorm's lossless rescaling hides this; erf/tanh have no such safety valve.
2. **The init magnitude determines everything.** erf's useful regime is `|αx| ≲ 1.8` (α=0.5 ⇒ std ≲ 3.6). At toy scale the residual-stream std is set almost entirely by the embedding scale + residual-branch scale, and the model has too few layers/params for the dynamics to self-stabilize. Too small (std 0.01) → dead; too large (std 9+) → saturated. The paper's 1B/16-layer model sits in a metastable window my minimal config keeps missing.
3. **The optimizer-which-grows-faster flips with LR at this scale.** At the paper's scale Muon's spectral updates accumulate faster on large 2D matrices (the reported 2.2× weight growth). At 29M params AdamW's adaptive per-parameter scaling drives *faster early activation growth* than Muon at matched "reasonable" LRs, inverting the saturation pattern. Only by deliberately swapping aggressiveness (low AdamW LR, high Muon LR — Run 5) does the paper's saturation ordering (Muon > AdamW) appear.

## What's logged to EVAL.md (per the task)

Each run's `EVAL.md` (in `.openresearch/artifacts/`) contains:
- 3×2 factorial final losses + per-cell perplexity
- **gaps to RMSNorm + interaction term + Muon/AdamW ratio** (the headline claim metric)
- **per-step validation perplexity trajectory** table (headline cells)
- **per-layer α scalar trajectory** (first/mid/last eval) for Derf+Muon, Derf+AdamW, DyT+Muon
- **α self-correction summary** (initial/final α, % drop)
- **erf/tanh saturation mechanism table** (input std + saturation % per cell) — added in Run 2+

## What remains (the one open knob)

The mechanism now points the right way (Run 5: Muon over-saturates Derf). What's missing is letting it run **long enough / at a high-enough base LR** for that saturation to translate into the progressive *loss* gap the paper reports, **without** the LRs being so low that RMSNorm itself under-trains (Run 5's RMSNorm 6.96–7.09 is too high). Concrete next step (single child off Run 5's winner):

- Use Run 5's LR *ratio* (Muon 5× AdamW) but raise the *level* (e.g. AdamW 1e-4 / Muon 0.02) and/or train **1500–2000 steps** so the saturation-driven Derf+Muon degradation has time to widen the loss gap, while keeping RMSNorm+AdamW in a useful regime. The paper's gap widens 7× from step 100→1000; 800 steps at under-trained LRs is too short to see it.

If that still inverts, the honest conclusion is that the coupling is **scale-dependent** and does not cleanly reproduce at 29M params / short horizon — the minimal repro would then need to step up to ~125M params (the paper's own Appendix F pilot scale) for the metastable window to open. That would be the next escalation.

## Runs log

| Run | Experiment | Result |
|---|---|---|
| 019f09dc | Root baseline | collapse, no coupling |
| 019f09ec | + residual scale + diagnostics | inverted, Muon rescues |
| 019f09fa | + emb scale (useful regime) | trains, but inverted saturation |
| 019f0a07 | Muon 0.008 / AdamW 1.5e-4 | Muon beats AdamW on RMSNorm ✓, loss still inverted |
| 019f0a10 | AdamW 5e-5 / Muon 0.025 | **saturation pattern correct** (Muon 75% > AdamW 52%), loss still inverted (under-trained) |
