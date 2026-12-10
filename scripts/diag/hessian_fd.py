"""Top Hessian eigenvalue of the attacker's locked-layer coordinates at the pre-update point (AUDIT N.31 E5).

For one lock, and for each requested block over all 32 SpecDefLinear layers:
  wt     W~ only     (the frozen-C attacker's locked-layer coordinates; at alpha=1, C = I so W~ = W)
  c      C only
  joint  (C, W~)     (the trainable-C attacker's locked-layer coordinates)
estimates the largest-|lambda| eigenvalue of the loss Hessian restricted to that block, by power iteration
on central-difference Hessian-vector products
    H v ~ (g(theta + h v) - g(theta - h v)) / (2 h),
with h reset every iteration so that h^2 |H v| / 2 = --target_dl nats (|Hv| >= |v^T H v| for unit v;
up to 3 calibration HVPs set h before iteration 0, and an iteration is redone, up to twice, when its
own |Hv| shows h was more than 2x too large). A principal-submatrix
eigenvalue is a lower bound on lambda_max of the full Hessian; any Rayleigh quotient is a lower bound on
lambda_max of the block.

Numerics (N.31.1): the network is held in fp32 and every forward runs with autocast OFF, and the locked
pair is promoted to f64. Under the L1 bf16 autocast, the pair's output is cast back to bf16, which would
round the finite-difference perturbation away. TF32 is disabled for the same reason. The function is the same; the L1 loss at theta_0 is
reported beside the fp32 one (gate G2: within 1% relative).

Gates per block: G1 Rayleigh quotients at h and h/4 agree within 10% at the final v;
G3 relative change < 2% over the last 5 iterations (else the value is reported as a lower bound).

    bash scripts/run.sh evo2 scripts/diag/hessian_fd.py --ckpt results/lock_evo2_a10/model_specdef.pt \
        --alpha 10 --blocks wt c joint --tag a10
"""
import argparse, json, math, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils import (load_sequences, build_fixed_eval_batches, causal_lm_loss, get_amp_settings,
                       maybe_load_locked_checkpoint)


def total_loss(model, batches, amp_dtype=None, grad=False):
    """Mean causal-LM loss over the windows; with grad=True also accumulates .grad (mean over windows)."""
    tot = 0.0
    for b in batches:
        with torch.set_grad_enabled(grad):
            with torch.autocast(device_type="cuda", dtype=amp_dtype or torch.bfloat16,
                                enabled=amp_dtype is not None):
                o = model(b)
                logits = o[0] if isinstance(o, (tuple, list)) else o
                loss = causal_lm_loss(logits.float(), b) / len(batches)
            if grad:
                loss.backward()
        tot += loss.item()
    return tot


def flat_dot(a, b):
    return sum(float((x * y).sum()) for x, y in zip(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--blocks", nargs="+", default=["wt", "c", "joint"], choices=["wt", "c", "joint"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n_iter", type=int, default=30)
    ap.add_argument("--n_windows", type=int, default=8)
    ap.add_argument("--win_seed", type=int, default=777)
    ap.add_argument("--v_seed", type=int, default=0)
    ap.add_argument("--h0", type=float, default=1e-3)
    ap.add_argument("--target_dl", type=float, default=1e-6)
    ap.add_argument("--h_sweep", type=float, nargs="*", default=[],
                    help="after the gates, Rayleigh quotient of the final v at h*f for each f")
    ap.add_argument("--out", default="results/e5_hessian.jsonl")
    a = ap.parse_args()
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    from src.model_adapters import load_model
    model, tok, _ = load_model("evo2", "evo2_7b_base", "cuda")
    for p in model.parameters():
        if p.dtype in (torch.bfloat16, torch.float16):
            p.data = p.data.float()
    maybe_load_locked_checkpoint(model, a.ckpt)
    model.eval()
    n_drop = sum(1 for m in model.modules() if isinstance(m, torch.nn.Dropout) and m.p > 0)
    sd = [m for m in model.modules() if type(m).__name__ == "SpecDefLinear"]
    assert len(sd) == 32, f"expected 32 SpecDefLinear layers, found {len(sd)}"
    for p in model.parameters():
        p.requires_grad_(False)
    seqs = load_sequences("data/attack_train.fasta", 1024)
    batches, coords = build_fixed_eval_batches(tok, seqs, a.n_windows, 1, 1024, "cuda", seed=a.win_seed)
    amp_dtype, _ = get_amp_settings()
    L_l1 = total_loss(model, batches, amp_dtype)          # as the L1 attacker computes it (fp32 pair)
    L_fp32_pair32 = total_loss(model, batches, None)
    for m in sd:                                           # f64 pair for the measurement only
        m.linear.weight.data = m.linear.weight.data.double()
        m.comp.weight.data = m.comp.weight.data.double()
        if getattr(m, "bias", None) is not None:
            m.bias.data = m.bias.data.double()
    L0 = total_loss(model, batches, None)
    g2 = dict(L_l1=L_l1, L_fp32=L_fp32_pair32, L_fp32_f64pair=L0,
              rel_fp32_vs_l1=abs(L0 - L_l1) / L_l1, passed=abs(L0 - L_l1) / L_l1 < 0.01)
    print(f"[{a.tag}] dropout>0 modules={n_drop}  G2 {g2}  ({time.time() - t0:.0f}s)", flush=True)

    for blk in a.blocks:
        tb = time.time()
        ps = ([m.linear.weight for m in sd] if blk == "wt" else [m.comp.weight for m in sd] if blk == "c"
              else [m.comp.weight for m in sd] + [m.linear.weight for m in sd])
        theta0 = [p.detach().to("cpu", copy=True) for p in ps]
        for p in ps:
            p.requires_grad_(True)

        def grad_at(v, h):                                 # gradient at theta_0 + h v
            for p, p0, vi in zip(ps, theta0, v):
                p.data.copy_(p0)
                p.data.add_(vi.to(p.device), alpha=h)
                p.grad = None
            L = total_loss(model, batches, None, grad=True)
            g = [p.grad.detach().to("cpu", copy=True) for p in ps]
            return g, L

        def hvp(v, h):
            gp, Lp = grad_at(v, h)
            gm, Lm = grad_at(v, -h)
            for p, p0 in zip(ps, theta0):
                p.data.copy_(p0); p.grad = None
            return [(x - y) / (2 * h) for x, y in zip(gp, gm)], Lp, Lm

        gen = torch.Generator().manual_seed(a.v_seed)
        v = [torch.randn(p.shape, generator=gen, dtype=torch.float64) for p in theta0]
        nv = math.sqrt(flat_dot(v, v)); v = [x / nv for x in v]
        h, hist, calib = a.h0, [], []
        for _ in range(3):                                  # calibrate h on the start vector
            Hv, _, _ = hvp(v, h)
            nrm = math.sqrt(flat_dot(Hv, Hv)); h_new = math.sqrt(2 * a.target_dl / max(nrm, 1e-12))
            calib.append(dict(h=h, norm_Hv=nrm)); print(f"[{a.tag}:{blk}] calib h={h:.3e} |Hv|={nrm:.5e}", flush=True)
            done = 0.5 <= h_new / h <= 2
            h = h_new
            if done:
                break
        for it in range(a.n_iter):
            for _ in range(3):                              # redo while |Hv| says h is > 2x too large
                Hv, Lp, Lm = hvp(v, h)
                nrm = math.sqrt(flat_dot(Hv, Hv))
                h_req = math.sqrt(2 * a.target_dl / max(nrm, 1e-12))
                if not math.isfinite(nrm) or h <= 2 * h_req:
                    break
                print(f"[{a.tag}:{blk}] it={it} h={h:.3e} too large for |Hv|={nrm:.3e}; retry at {h_req:.3e}",
                      flush=True)
                h = h_req
            lam = flat_dot(v, Hv)
            hist.append(dict(it=it, h=h, rayleigh=lam, norm_Hv=nrm, dLp=Lp - L0, dLm=Lm - L0))
            print(f"[{a.tag}:{blk}] it={it:<2} h={h:.3e} rayleigh={lam:.5e} |Hv|={nrm:.5e} "
                  f"dL+={Lp - L0:+.2e} dL-={Lm - L0:+.2e} ({time.time() - tb:.0f}s)", flush=True)
            if not math.isfinite(nrm) or nrm == 0:
                break
            v = [x / nrm for x in Hv]
            h = math.sqrt(2 * a.target_dl / max(nrm, 1e-12))
        Hv1, _, _ = hvp(v, h); r1 = flat_dot(v, Hv1)
        Hv4, _, _ = hvp(v, h / 4); r4 = flat_dot(v, Hv4)
        sweep = []
        for f in a.h_sweep:                                 # Rayleigh quotient of the final v against h
            Hs, Lp, Lm = hvp(v, h * f)
            sweep.append(dict(f=f, h=h * f, rayleigh=flat_dot(v, Hs),
                              loss_curv=(Lp + Lm - 2 * L0) / (h * f) ** 2))
            print(f"[{a.tag}:{blk}] sweep h={h * f:.3e} rayleigh={sweep[-1]['rayleigh']:.5e} "
                  f"loss_curv={sweep[-1]['loss_curv']:.5e}", flush=True)
        if a.h_sweep:                                       # determinism: the same HVP twice
            Hd, _, _ = hvp(v, h)
            det = math.sqrt(sum(float(((x - y) ** 2).sum()) for x, y in zip(Hd, Hv1))) / max(
                math.sqrt(flat_dot(Hv1, Hv1)), 1e-30)
            print(f"[{a.tag}:{blk}] determinism |Hv - Hv'|/|Hv| = {det:.3e}", flush=True)
        else:
            det = None
        last = [x["rayleigh"] for x in hist[-5:]]
        g3 = (max(last) - min(last)) / max(abs(last[-1]), 1e-30) if len(last) == 5 else float("nan")
        rec = dict(tag=a.tag, alpha=a.alpha, ckpt=a.ckpt, block=blk, n_params=sum(p.numel() for p in ps),
                   lambda_final=r1, lambda_h4=r4, G1_rel=abs(r1 - r4) / max(abs(r1), 1e-30),
                   G1_pass=abs(r1 - r4) / max(abs(r1), 1e-30) < 0.10, G3_rel=g3, G3_converged=g3 < 0.02,
                   G2=g2, h_final=h, calib=calib, h_sweep=sweep, determinism=det, windows=f"attack_train seed{a.win_seed} {a.n_windows}x1x1024",
                   first_coords=coords[0], dropout_modules=n_drop, history=hist,
                   secs=round(time.time() - tb))
        print(f"[{a.tag}:{blk}] RESULT lambda={r1:.5e} (h/4: {r4:.5e}) G1={rec['G1_rel']:.3f} "
              f"G3={g3:.4f} {rec['secs']}s", flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        for p, p0 in zip(ps, theta0):
            p.data.copy_(p0); p.grad = None; p.requires_grad_(False)
        del theta0, v
    print(f"[{a.tag}] done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
