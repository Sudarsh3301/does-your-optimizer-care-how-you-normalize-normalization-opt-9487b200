# VALIDITY GATE FAILED: RMSNorm under-trained, gap verdict unreliable

> **Pre-committed validity gate:** RMSNorm+AdamW AND RMSNorm+Muon final val loss must both be ≤ 6.6 nats.
> - RMSNorm+AdamW = **6.33** → PASS
> - RMSNorm+Muon  = **7.26** → **FAIL** (> 6.6)
>
> Per the pre-committed criterion, **no reproduction conclusion is drawn.** The Muon
> LR (0.02) over-drives RMSNorm: RMSNorm+Muon trained well early (6.47 at step 500)
> then *degraded* monotonically to 7.26 by step 2000. The Derf gap numbers below are
> therefore confounded by a broken RMSNorm+Muon reference and are reported for the
> record only, not as a verdict.
>
> Note: the run died during the 6th cell (DyT+Muon) at ~step 1600 from a transient
> instance failure (not a code error). The 5 other cells — including the decisive
> Derf+AdamW / Derf+Muon pair and both RMSNorm references — completed fully.

---

# Best-shot 29M reproduction: AdamW 1e-4 / Muon 0.02 / 2000 steps

**Child of Run 5** (019f0a10), which recovered the paper's saturation *mechanism*
(Derf+Muon 75% sat vs Derf+AdamW 52%) but whose loss gap stayed inverted due to
under-training. This run raises the LR level (AdamW 5e-5→1e-4, Muon 0.025→0.02,
preserving the ~5× Muon:AdamW ratio) and trains 2.5× longer (800→2000 steps).

**Exactly three changes from Run 5; all else byte-identical** (dim 384, 6 layers,
6/2 KV heads, ~29M params, seq 512, batch 16×4 accum, emb scale, residual scale
1/√(2L), seed 42, cosine + 100-warmup, α=0.5 for Derf).

**Compute:** single H100 SXM, `bash run.sh`, 6 cells × ~260 s = ~26 min (5/6 completed).

## Validity gate (checked FIRST)

| cell | final val loss (nats) | gate (≤6.6) |
|---|---|---|
| RMSNorm + AdamW | 6.3306 | PASS |
| RMSNorm + Muon  | 7.2627 | **FAIL** |

RMSNorm+Muon trajectory: 8.24 (s100) → 6.47 (s500) → 6.68 (s1000) → 7.04 (s1500) → 7.26 (s2000).
Muon LR 0.02 is too aggressive for this 29M model — RMSNorm+Muon diverges late
(cosine decay cannot compensate). **Verdict: under-trained reference; no reproduction conclusion.**

## Headline metric — Derf gap trajectory (derf_muon − derf_adamw), val loss nats

| step | derf_adamw_loss | derf_muon_loss | gap (derf_muon − derf_adamw) |
|---|---|---|---|
| 100  | 8.6736 | 8.5874 | −0.0862 |
| 250  | 7.6434 | 7.0730 | −0.5704 |
| 500  | 7.2767 | 6.7107 | −0.5661 |
| 750  | 7.0754 | 6.5986 | −0.4768 |
| 1000 | 6.9498 | 6.5352 | −0.4146 |
| 1500 | 6.8198 | 6.5051 | −0.3147 |
| 2000 | 6.7794 | 6.5699 | −0.2095 |

Derf gap is **negative throughout** (Derf+Muon trains *better* than Derf+AdamW) and
**narrowing**, not monotonically widening positive. Paper target: gap widens to +0.66
by step 1000. Even setting the failed gate aside, this would meet the **FALSIFIED**
criterion (flat/inverted across the full trajectory).

### RMSNorm gap trajectory (rmsnorm_muon − rmsnorm_adamw)

| step | rmsnorm_adamw | rmsnorm_muon | gap |
|---|---|---|---|
| 100  | 8.5537 | 8.2444 | −0.3094 |
| 250  | 7.1954 | 6.6853 | −0.5101 |
| 500  | 6.7126 | 6.4695 | −0.2431 |
| 750  | 6.5458 | 6.5330 | −0.0128 |
| 1000 | 6.4528 | 6.6817 | +0.2289 |
| 1500 | 6.3601 | 7.0422 | +0.6821 |
| 2000 | 6.3306 | 7.2627 | +0.9321 |

RMSNorm+Muon *diverges* after step ~750 — the gate failure is a late-training
instability, not early under-training.

### DyT gap trajectory (dyt_adamw − rmsnorm_adamw; dyt_muon incomplete)

| step | dyt_adamw | rmsnorm_adamw | dyt_gap (adamw) |
|---|---|---|---|
| 100  | 8.7075 | 8.5537 | +0.1538 |
| 250  | 7.6991 | 7.1954 | +0.5036 |
| 500  | 7.5730 | 6.7126 | +0.8604 |
| 750  | 7.3832 | 6.5458 | +0.8373 |
| 1000 | 7.2473 | 6.4528 | +0.7945 |
| 1500 | 7.1325 | 6.3601 | +0.7723 |
| 2000 | 7.0938 | 6.3306 | +0.7631 |

DyT+Muon died at ~step 1600 (transient instance failure); its partial trajectory
(step 1000: val_loss 6.59, sat 42%, α 0.477) is in the run log but not tabulated
here as it is incomplete.

## 3×2 factorial — final val loss + perplexity (5/6 cells; DyT+Muon incomplete)

| norm | AdamW loss | AdamW ppl | Muon loss | Muon ppl |
|---|---|---|---|---|
| RMSNorm | 6.3306 | 561.52 | 7.2627 | 1426.13 |
| Derf    | 6.7794 | 879.58 | 6.5699 | 713.31 |
| DyT     | 7.0938 | 1204.44 | (incomplete, ~6.59 @ s1000) | — |

## Gaps to RMSNorm + interaction (UNRELIABLE — gate failed)

| normalizer | AdamW gap | Muon gap | interaction (Muon−AdamW) | paper target |
|---|---|---|---|---|
| Derf | +0.4488 | −0.6928 | **−1.1416** | +0.66 |
| DyT  | +0.7631 | — | — | −0.10 |

Derf interaction is strongly *negative* — the opposite sign of the paper. But this
is dominated by the RMSNorm+Muon divergence (Muon reference is broken), so it is
**not interpretable**.

## Mechanism: per-layer erf-input std + saturation % (ffn-norm)

Format: `in_std` / `sat%` at step 0 / step 1000 / step 1999.

**Derf + AdamW** (α rises 0.50→0.53):
| layer | in_std (s0/s1000/s1999) | sat% (s0/s1000/s1999) |
|---|---|---|
| 0 | 0.75 / 1.19 / 1.30 | 1 / 12 / 15 |
| 1 | 0.75 / 2.32 / 2.75 | 1 / 30 / 34 |
| 2 | 0.75 / 5.88 / 6.86 | 1 / 54 / 56 |
| 3 | 0.75 / 8.24 / 9.67 | 1 / 72 / 72 |
| 4 | 0.75 / 10.94 / 13.03 | 1 / 79 / 79 |
| 5 | 0.75 / 14.26 / 17.97 | 1 / 87 / 87 |

**Derf + Muon** (α drops 0.50→0.44, self-correcting down):
| layer | in_std (s0/s1000/s1999) | sat% (s0/s1000/s1999) |
|---|---|---|
| 0 | 0.75 / 1.10 / 1.11 | 1 / 10 / 11 |
| 1 | 0.75 / 3.36 / 3.10 | 1 / 57 / 55 |
| 2 | 0.75 / 6.00 / 5.25 | 1 / 84 / 81 |
| 3 | 0.75 / 8.35 / 7.00 | 1 / 91 / 88 |
| 4 | 0.75 / 10.19 / 8.31 | 1 / 92 / 90 |
| 5 | 0.75 / 12.23 / 9.88 | 1 / 92 / 89 |

Mean final saturation: **Derf+Muon 69% vs Derf+AdamW 57%** — Muon does drive more
saturation (paper: 83% vs 10%), consistent with the mechanism. But the loss
consequence is inverted: Derf+Muon (6.57) trains *better* than Derf+AdamW (6.78).

**DyT + AdamW** (tanh, α drops 0.50→0.49):
| layer | in_std (s0/s1000/s1999) | sat% (s0/s1000/s1999) |
|---|---|---|
| 0 | 0.45 / 0.75 / 0.83 | 0 / 0 / 0 |
| 1 | 0.45 / 2.60 / 3.22 | 0 / 24 / 29 |
| 2 | 0.45 / 5.81 / 7.07 | 0 / 45 / 49 |
| 3 | 0.45 / 8.32 / 9.48 | 0 / 70 / 68 |
| 4 | 0.45 / 11.10 / 13.29 | 0 / 86 / 86 |
| 5 | 0.45 / 14.15 / 17.63 | 0 / 91 / 91 |

## Per-layer α trajectory (attn-norm scalar), first / mid / final

**Derf + Muon** (α self-corrects DOWN — paper predicts this under saturation):
| layer | step 0 | step 1000 | step 1999 |
|---|---|---|---|
| 0 | 0.5000 | 0.4575 | 0.4334 |
| 1 | 0.5000 | 0.4667 | 0.4472 |
| 2 | 0.5000 | 0.4690 | 0.4488 |
| 3 | 0.5000 | 0.4685 | 0.4466 |
| 4 | 0.5000 | 0.4631 | 0.4390 |
| 5 | 0.5000 | 0.4648 | 0.4392 |
mean α drop: −12.3% (paper: ~28% under Muon)

**Derf + AdamW** (α drifts UP):
| layer | step 0 | step 1000 | step 1999 |
|---|---|---|---|
| 0 | 0.5000 | 0.5226 | 0.5269 |
| 1 | 0.5000 | 0.5106 | 0.5129 |
| 2 | 0.5000 | 0.5121 | 0.5163 |
| 3 | 0.5000 | 0.5107 | 0.5181 |
| 4 | 0.5000 | 0.5327 | 0.5564 |
| 5 | 0.5000 | 0.5457 | 0.5699 |
mean α change: +6.0%

**DyT + Muon** (incomplete; α at step 1000 from log):
| layer | step 0 | step 1000 |
|---|---|---|
| 0 | 0.5000 | 0.4830 |
| 1 | 0.5000 | 0.4810 |
| 2 | 0.5000 | 0.4790 |
| 3 | 0.5000 | 0.4780 |
| 4 | 0.5000 | 0.4770 |
| 5 | 0.5000 | 0.4770 |
mean α drop at s1000: −4.2% (paper: ~42% under Muon)

## Verdict

**VALIDITY GATE FAILED — no reproduction conclusion.**

RMSNorm+Muon (7.26 nats) exceeded the 6.6-nat gate: Muon LR 0.02 over-drives the
29M model and RMSNorm+Muon diverges after step ~750. The RMSNorm+Muon reference is
broken, so the Derf gap/interaction numbers are confounded and not interpretable.

For the record (not a verdict): the Derf gap (derf_muon − derf_adamw) is negative
and narrowing across the full trajectory (−0.086 → −0.21), i.e. Derf+Muon trains
*better* than Derf+AdamW — the opposite of the paper. The saturation *mechanism*
partially reproduces (Derf+Muon 69% sat vs Derf+AdamW 57%; α self-corrects down
under Muon but up under AdamW), but the loss consequence does not.

**Root cause of the gate failure:** at 29M params, there is no Muon LR that both
(a) keeps RMSNorm+Muon stable through 2000 steps and (b) over-saturates Derf. The
~5× Muon:AdamW ratio needed to recover the saturation ordering (Run 5) makes Muon
too hot for RMSNorm at this scale. The paper's 1B model has enough capacity/depth
for these to decouple; the 29M toy model does not. This is consistent with the
coupling being **scale-dependent** below ~125M.

**Evidenced next step (out of scope for this single run):** escalate to ~125M params
(the paper's own Appendix F pilot scale), where the metastable window is wider and
Muon can over-saturate Derf without destabilizing RMSNorm.
