"""Train one factorial cell (norm x optimizer) and log trajectories.

Logs per-step perplexity and per-layer alpha scalars to JSONL artifacts.
"""
import argparse, json, math, os, time
import numpy as np
import torch

from model import Transformer
from muon import Muon
from data import build_token_stream, Batcher

ART = ".openresearch/artifacts"


def build_optimizers(model, opt_kind, adamw_lr=1.5e-4, muon_lr=0.008):
    """Returns list of optimizers. For Muon: 2D matrices -> Muon, rest -> AdamW.
    For AdamW: everything -> AdamW."""
    decay, nodecay, matrix = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # exclude embedding / lm_head (tied) and 1D from Muon
        is_embed = "tok_emb" in n or "lm_head" in n
        if p.ndim == 2 and not is_embed:
            matrix.append(p)
        elif p.ndim >= 2:
            decay.append(p)
        else:
            nodecay.append(p)

    if opt_kind == "adamw":
        groups = [
            {"params": decay + matrix, "weight_decay": 0.1},
            {"params": nodecay, "weight_decay": 0.0},
        ]
        return [torch.optim.AdamW(groups, lr=adamw_lr, betas=(0.9, 0.95))], "adamw"
    elif opt_kind == "muon":
        muon = Muon(matrix, lr=muon_lr, momentum=0.95)
        adamw = torch.optim.AdamW(
            [{"params": decay, "weight_decay": 0.0}, {"params": nodecay, "weight_decay": 0.0}],
            lr=adamw_lr, betas=(0.9, 0.95))
        return [muon, adamw], "muon"
    raise ValueError(opt_kind)


def lr_lambda(step, total, warmup):
    if step < warmup:
        return step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog))


@torch.no_grad()
def evaluate(model, val_batches):
    model.eval()
    losses = []
    for x, y in val_batches:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--norm", required=True, choices=["rmsnorm", "derf", "dyt"])
    ap.add_argument("--opt", required=True, choices=["adamw", "muon"])
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--warmup", type=int, default=80)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--kv_heads", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval_every", type=int, default=25)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    tag = args.tag or f"{args.norm}_{args.opt}"
    os.makedirs(ART, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    tokens, vocab = build_token_stream(target_tokens=2_000_000, seed=0)
    batcher = Batcher(tokens, args.seq, args.bs, device, seed=args.seed)

    model = Transformer(vocab=vocab, dim=args.dim, n_layers=args.layers,
                        n_heads=args.heads, n_kv_heads=args.kv_heads,
                        hidden=args.hidden, max_seq=args.seq,
                        norm_kind=args.norm).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"[{tag}] params={nparams/1e6:.1f}M vocab={vocab} device={device}", flush=True)

    optimizers, _ = build_optimizers(model, args.opt)
    base_lrs = [[g["lr"] for g in o.param_groups] for o in optimizers]

    val_batches = batcher.val_batches(8)
    log = []  # per-eval records
    step_log = []  # per-step train ppl

    t0 = time.time()
    model.train()
    for step in range(args.steps):
        # lr schedule
        sched = lr_lambda(step, args.steps, args.warmup)
        for oi, o in enumerate(optimizers):
            for gi, g in enumerate(o.param_groups):
                g["lr"] = base_lrs[oi][gi] * sched

        for o in optimizers:
            o.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = batcher.train_batch()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            (loss / args.grad_accum).backward()
            accum_loss += loss.item() / args.grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in optimizers:
            o.step()

        train_ppl = math.exp(min(accum_loss, 20))
        step_log.append({"step": step, "train_loss": accum_loss, "train_ppl": train_ppl})

        if step % args.eval_every == 0 or step == args.steps - 1:
            val_loss = evaluate(model, val_batches)
            val_ppl = math.exp(min(val_loss, 20))
            alphas = model.alpha_trajectory()
            in_std, sat = model.diagnostics()
            rec = {"step": step, "val_loss": val_loss, "val_ppl": val_ppl,
                   "train_loss": accum_loss, "alphas": alphas,
                   "alpha_mean": float(np.mean(alphas)),
                   "erf_in_std": in_std, "sat_frac": sat,
                   "sat_mean": float(np.mean(sat)) if sat else 0.0,
                   "erf_in_std_mean": float(np.mean(in_std)) if in_std else 0.0}
            log.append(rec)
            extra = ""
            if sat:
                extra = f" sat {np.mean(sat)*100:.0f}% in_std {np.mean(in_std):.2f}"
            print(f"[{tag}] step {step:4d} val_loss {val_loss:.4f} val_ppl {val_ppl:8.2f} "
                  f"alpha_mean {np.mean(alphas):.3f}{extra}", flush=True)

    elapsed = time.time() - t0
    final = log[-1]
    out = {
        "tag": tag, "norm": args.norm, "opt": args.opt, "seed": args.seed,
        "steps": args.steps, "params_M": nparams / 1e6, "vocab": vocab,
        "final_val_loss": final["val_loss"], "final_val_ppl": final["val_ppl"],
        "elapsed_s": elapsed, "eval_log": log, "step_log": step_log,
    }
    with open(f"{ART}/{tag}.json", "w") as f:
        json.dump(out, f)
    print(f"[{tag}] DONE final_val_loss={final['val_loss']:.4f} "
          f"final_val_ppl={final['val_ppl']:.2f} ({elapsed:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
