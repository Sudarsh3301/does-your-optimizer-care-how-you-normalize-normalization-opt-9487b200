"""Run the minimal Derf/Muon factorial and write EVAL.md.

Cells (minimal repro of arXiv 2604.01563 core claim):
  1. RMSNorm + AdamW   (baseline reference)
  2. Derf    + Muon    (failure condition)
  3. Derf    + AdamW   (confound control)
  4. DyT     + Muon    (confound control: bounded normalizer w/o coupling)
  + RMSNorm + Muon and DyT + AdamW so gaps-to-RMSNorm are computable per optimizer.

Core claim: Derf's gap to RMSNorm is ~3x larger under Muon than AdamW
(interaction = Muon_gap - AdamW_gap > 0), while DyT shows no such coupling.
"""
import json, math, os, subprocess, sys

ART = ".openresearch/artifacts"
STEPS = int(os.environ.get("STEPS", "800"))

# Full 3x2 factorial so gaps-to-RMSNorm are exact under each optimizer.
CELLS = [
    ("rmsnorm", "adamw"),
    ("rmsnorm", "muon"),
    ("derf", "adamw"),
    ("derf", "muon"),
    ("dyt", "adamw"),
    ("dyt", "muon"),
]


def run_cell(norm, opt):
    tag = f"{norm}_{opt}"
    print(f"\n===== CELL {tag} =====", flush=True)
    cmd = [sys.executable, "train.py", "--norm", norm, "--opt", opt,
           "--steps", str(STEPS), "--tag", tag]
    subprocess.run(cmd, check=True)
    with open(f"{ART}/{tag}.json") as f:
        return json.load(f)


def fmt_traj(results, key="val_ppl"):
    """Per-step (eval) ppl table for the 4 headline cells."""
    headline = ["rmsnorm_adamw", "derf_muon", "derf_adamw", "dyt_muon"]
    steps = [r["step"] for r in results["rmsnorm_adamw"]["eval_log"]]
    lines = ["| step | " + " | ".join(headline) + " |",
             "|---|" + "---|" * len(headline)]
    by_step = {}
    for tag in headline:
        for r in results[tag]["eval_log"]:
            by_step.setdefault(r["step"], {})[tag] = r[key]
    for s in steps:
        row = [str(s)]
        for tag in headline:
            v = by_step.get(s, {}).get(tag)
            row.append(f"{v:.1f}" if v is not None else "-")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def fmt_alpha_traj(results):
    """Per-layer alpha (attn norm) at first/mid/last eval for derf_muon & derf_adamw & dyt_muon."""
    lines = []
    for tag in ["derf_muon", "derf_adamw", "dyt_muon"]:
        log = results[tag]["eval_log"]
        first, mid, last = log[0], log[len(log)//2], log[-1]
        lines.append(f"\n**{tag}** per-layer alpha (attn-norm scalar):\n")
        lines.append("| layer | " + f"step {first['step']} | step {mid['step']} | step {last['step']} |")
        lines.append("|---|---|---|---|")
        n = len(first["alphas"])
        for L in range(n):
            lines.append(f"| {L} | {first['alphas'][L]:.4f} | {mid['alphas'][L]:.4f} | {last['alphas'][L]:.4f} |")
    return "\n".join(lines)


def main():
    os.makedirs(ART, exist_ok=True)
    results = {}
    for norm, opt in CELLS:
        results[f"{norm}_{opt}"] = run_cell(norm, opt)

    L = {k: v["final_val_loss"] for k, v in results.items()}
    P = {k: v["final_val_ppl"] for k, v in results.items()}

    # Gaps to RMSNorm under each optimizer (in nats, like the paper)
    derf_gap_adamw = L["derf_adamw"] - L["rmsnorm_adamw"]
    derf_gap_muon = L["derf_muon"] - L["rmsnorm_muon"]
    dyt_gap_adamw = L["dyt_adamw"] - L["rmsnorm_adamw"]
    dyt_gap_muon = L["dyt_muon"] - L["rmsnorm_muon"]
    derf_interaction = derf_gap_muon - derf_gap_adamw
    dyt_interaction = dyt_gap_muon - dyt_gap_adamw
    ratio = derf_gap_muon / derf_gap_adamw if derf_gap_adamw > 1e-6 else float("inf")

    claim_ok = (derf_gap_muon > derf_gap_adamw) and (derf_interaction > dyt_interaction) and (ratio > 1.8)

    lines = []
    lines.append("# Minimal Reproduction: Normalization-Optimizer Coupling (arXiv 2604.01563)\n")
    lines.append("**Paper core claim:** Derf-layer's perplexity gap to RMSNorm grows ~3x larger "
                 "under Muon than under AdamW (interaction +0.66 nats in the paper), while DyT "
                 "(bounded-normalizer control) shows no such coupling.\n")
    lines.append(f"**Minimal config:** Llama-style decoder, dim=384, 6 layers, 6 heads / 2 KV "
                 f"(GQA), SwiGLU, RoPE; seq 512, ~{results['derf_muon']['params_M']:.0f}M params; "
                 f"{STEPS} steps; AdamW LR 3e-4, Muon LR 0.02 (paper's LRs). Single GPU.\n")

    verdict = "REPRODUCED" if claim_ok else "NOT REPRODUCED"
    lines.append(f"## Verdict: {verdict}\n")

    lines.append("## Core result: 3x2 factorial (final validation loss, nats)\n")
    lines.append("| norm | AdamW | Muon |")
    lines.append("|---|---|---|")
    for norm in ["rmsnorm", "derf", "dyt"]:
        lines.append(f"| {norm} | {L[norm+'_adamw']:.4f} | {L[norm+'_muon']:.4f} |")
    lines.append("")

    lines.append("## Gap to RMSNorm & interaction (the headline claim)\n")
    lines.append("| normalizer | AdamW gap | Muon gap | Muon/AdamW ratio | interaction (Muon-AdamW) |")
    lines.append("|---|---|---|---|---|")
    lines.append(f"| **Derf** | {derf_gap_adamw:+.3f} | {derf_gap_muon:+.3f} | "
                 f"{ratio:.2f}x | {derf_interaction:+.3f} |")
    dyt_ratio = dyt_gap_muon / dyt_gap_adamw if abs(dyt_gap_adamw) > 1e-6 else float('nan')
    lines.append(f"| DyT (control) | {dyt_gap_adamw:+.3f} | {dyt_gap_muon:+.3f} | "
                 f"{dyt_ratio:.2f}x | {dyt_interaction:+.3f} |")
    lines.append("")
    lines.append(f"- **Derf gap grows {ratio:.2f}x under Muon vs AdamW** "
                 f"(paper: ~3x; +0.97 vs +0.31).")
    lines.append(f"- **Derf interaction = {derf_interaction:+.3f} nats** (paper: +0.66).")
    lines.append(f"- **DyT interaction = {dyt_interaction:+.3f} nats** (paper: -0.10; "
                 f"control shows no/negative coupling).")
    lines.append(f"- Claim holds iff Derf-Muon gap > Derf-AdamW gap AND Derf interaction > "
                 f"DyT interaction AND ratio>1.8 -> **{claim_ok}**\n")

    lines.append("## Final perplexity per cell\n")
    lines.append("| cell | final val loss | final val ppl |")
    lines.append("|---|---|---|")
    for k in ["rmsnorm_adamw", "rmsnorm_muon", "derf_adamw", "derf_muon", "dyt_adamw", "dyt_muon"]:
        lines.append(f"| {k} | {L[k]:.4f} | {P[k]:.2f} |")
    lines.append("")

    lines.append("## Per-step validation perplexity trajectory (headline cells)\n")
    lines.append(fmt_traj(results))
    lines.append("")

    lines.append("## Per-layer alpha (α) scalar trajectories\n")
    lines.append("Derf/DyT learnable α per attention-norm site. Under Muon, Derf's α should "
                 "self-correct (drop) as activations saturate erf; the paper reports ~28% α drop "
                 "for Derf vs ~42% for DyT.\n")
    lines.append(fmt_alpha_traj(results))
    lines.append("")

    # saturation mechanism evidence
    lines.append("\n## Mechanism: erf/tanh saturation under Muon vs AdamW\n")
    lines.append("Paper: Muon's faster weight growth drives Derf into erf saturation "
                 "(~83% Muon vs ~10% AdamW at layer 15, step 950); DyT saturates far less.\n")
    lines.append("| cell | final erf/tanh input std | final saturation % |")
    lines.append("|---|---|---|")
    for tag in ["derf_adamw", "derf_muon", "dyt_adamw", "dyt_muon"]:
        last = results[tag]["eval_log"][-1]
        lines.append(f"| {tag} | {last.get('erf_in_std_mean', 0):.2f} | "
                     f"{last.get('sat_mean', 0)*100:.1f}% |")
    lines.append("")
    derf_sat_a = results["derf_adamw"]["eval_log"][-1].get("sat_mean", 0) * 100
    derf_sat_m = results["derf_muon"]["eval_log"][-1].get("sat_mean", 0) * 100
    lines.append(f"- Derf saturation: AdamW {derf_sat_a:.0f}% vs Muon {derf_sat_m:.0f}% "
                 f"(paper: 10% vs 83%).\n")

    # alpha drop summary
    lines.append("\n### α self-correction summary (mean over layers)\n")
    lines.append("| cell | initial α | final α | % drop |")
    lines.append("|---|---|---|---|")
    for tag in ["derf_adamw", "derf_muon", "dyt_adamw", "dyt_muon"]:
        log = results[tag]["eval_log"]
        a0, a1 = log[0]["alpha_mean"], log[-1]["alpha_mean"]
        drop = 100 * (a0 - a1) / a0 if a0 != 0 else 0
        lines.append(f"| {tag} | {a0:.4f} | {a1:.4f} | {drop:+.1f}% |")
    lines.append("")

    with open("EVAL.md", "w") as f:
        f.write("\n".join(lines))
    # also drop a copy in artifacts
    with open(f"{ART}/EVAL.md", "w") as f:
        f.write("\n".join(lines))
    print("\n" + "\n".join(lines[:40]))
    print(f"\n[run] CLAIM REPRODUCED = {claim_ok}")


if __name__ == "__main__":
    main()
