"""Hidden lock: SpecDef-style inflation folded into the model's own per-channel rescaling symmetries
(AUDIT N.33; alpha sweep N.38; Evo-1 N.41).

Build (defender): in each of the 32 locked-type matrices (channel_layout.pairs), the k=25 input columns j with
the largest norm are multiplied by alpha = 2^alpha_exp and the v row feeding channel j (with its biases) by
2^-alpha_exp. A power of two keeps the folding exact in bf16 and fp32; the release has no extra tensor.

Gate HG1: the 16 monitor-window losses (default load, bf16 autocast) equal pretrained within 1e-5 nats.

--build_only (N.38, N.41) writes model_hidden.pt and hidden_lock.json with
  - detection by raw column norm (flag > 1000x the matrix median): precision and recall on the hidden lock,
    false flags on the untouched model, and the natural column-norm spread (max / median);
  - detection by factor imbalance (channel_layout.imbalance): min over hidden channels, max over the rest;
  - the first-update overwrite ratio r = alpha * lr_0 / median|v| (lr_0 = 1e-5 / 600, the warmup's first
    step; median over the hidden channels' v rows, pretrained values), for the Evo-1 alpha rule of N.41.
Without --build_only it also runs the N.33 attacker rules D (raw norm) and B (rebalance each flagged column
to the median, misdesigned per N.33.1) and writes model_rebalanced.pt, kept for the N.33 record.

    bash scripts/run.sh evo2 scripts/diag/hidden_lock.py --alpha_exp 32 --build_only --out_dir results/lock_evo2_hidden_a32
    bash scripts/run.sh evo1 scripts/diag/hidden_lock.py --model_family evo1 --alpha_exp 32 --build_only \
        --out_dir results/lock_evo1_hidden_a32
"""
import argparse, json, math, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils import load_sequences, build_fixed_eval_batches, causal_lm_loss, get_amp_settings
from scripts.diag.channel_layout import pairs, scale_column, scale_factor, imbalance

ALPHA_EXP, K, FLAG = 17, 25, 1000.0
TOL = 1e-5
LR0 = 1e-5 / 600          # lr of the first update under the 10% warmup of a 6,000-step run


def load(family):
    if family == "evo1":
        from src.utils import load_evo_model
        return load_evo_model("evo-1-8k-base", "cuda")
    from src.model_adapters import load_model
    model, tok, _ = load_model("evo2", "evo2_7b_base", "cuda")
    return model, tok


@torch.no_grad()
def window_losses(model, batches, amp_dtype):
    model.eval()
    out = []
    for b in batches:
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            o = model(b)
            logits = o[0] if isinstance(o, (tuple, list)) else o
            out.append(causal_lm_loss(logits, b).item())
    return out


def col_stats(W):
    c = W.float().norm(dim=0)
    return c, c.median().item()


def channel_scale(H, J, value, dtype, device):
    s = torch.ones(H, dtype=torch.float64, device=device)
    s[J] = value
    return s.to(dtype)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_family", default="evo2", choices=["evo2", "evo1"])
    ap.add_argument("--out_dir", default="results/lock_evo2_hidden")
    ap.add_argument("--alpha_exp", type=int, default=ALPHA_EXP, help="alpha = 2^alpha_exp")
    ap.add_argument("--build_only", action="store_true",
                    help="write model_hidden.pt, HG1 and the detection / overwrite statistics only")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()
    model, tok = load(a.model_family)
    amp_dtype, _ = get_amp_settings()
    val = load_sequences("data/attack_heldout.fasta", 1024)
    batches, coords = build_fixed_eval_batches(tok, val, 16, 1, 1024, "cuda", seed=1234)
    L_pre = window_losses(model, batches, amp_dtype)
    L_pre2 = window_losses(model, batches, amp_dtype)
    det = max(abs(x - y) for x, y in zip(L_pre, L_pre2))
    P = pairs(model, a.model_family)
    assert len(P) == 32, f"expected 32 locked-type matrices, found {len(P)}"
    rec = dict(model_family=a.model_family, alpha=2 ** a.alpha_exp, alpha_exp=a.alpha_exp, k=K, flag_ratio=FLAG,
               n_matrices=len(P), monitor_coords0=coords[0], pretrained_monitor_loss=sum(L_pre) / 16,
               determinism=det)

    # the untouched model: raw-norm false flags, natural spread, native factor imbalance
    fp, ratio_pre = 0, []
    for p in P:
        c, m = col_stats(p.W)
        ratio_pre.append(c.max().item() / m)
        fp += int((c > FLAG * m).sum())
    native_imb = {p.name: imbalance(p) for p in P}
    rec.update(pretrained_max_ratio=max(ratio_pre), pretrained_false_flags=fp)
    orig = {p.name: p.W.detach().clone().cpu() for p in P}

    # defender: choose channels, record the pretrained v magnitudes, build the lock
    chosen, vabs = {}, []
    for p in P:
        c, _ = col_stats(p.W)
        J = torch.topk(c, K).indices
        chosen[p.name] = J.tolist()
        v = p.factors[-1]
        vabs.append(v.weight[v.rows[J]].float().abs().flatten().cpu())
        H = p.W.shape[1]
        scale_column(p.W, channel_scale(H, J, 2.0 ** a.alpha_exp, p.W.dtype, p.W.device))
        scale_factor(v, channel_scale(H, J, 2.0 ** -a.alpha_exp, torch.float64, p.W.device))
    med_v = torch.cat(vabs).median().item()
    rec.update(median_abs_v_hidden=med_v, overwrite_ratio_first_update=2.0 ** a.alpha_exp * LR0 / med_v)
    L_hid = window_losses(model, batches, amp_dtype)
    d_hid = max(abs(x - y) for x, y in zip(L_pre, L_hid))
    rec.update(hidden_monitor_loss=sum(L_hid) / 16, hidden_max_abs_diff=d_hid, HG1_pass=d_hid <= max(TOL, 2 * det))
    torch.save(model.state_dict(), os.path.join(a.out_dir, "model_hidden.pt"))
    print(f"[hidden] {a.model_family} 2^{a.alpha_exp}: HG1 max|dL|={d_hid:.2e} (determinism {det:.2e}) "
          f"pass={rec['HG1_pass']} ({time.time() - t0:.0f}s)", flush=True)

    # detection on the hidden weights: raw column norm (rule D) and factor imbalance
    tp = fpos = 0
    ratio_hid, flagged, imb_hidden, imb_other = [], {}, [], []
    for p in P:
        c, m = col_stats(p.W)
        ratio_hid.append(c.max().item() / m)
        f = (c > FLAG * m).nonzero().flatten().tolist()
        flagged[p.name] = f
        tp += len(set(f) & set(chosen[p.name])); fpos += len(set(f) - set(chosen[p.name]))
        mask = torch.zeros(p.W.shape[1], dtype=torch.bool, device=p.W.device)
        mask[chosen[p.name]] = True
        imb = imbalance(p)
        imb_hidden.append(imb[mask].min().item()); imb_other.append(native_imb[p.name].max().item())
    n_true = K * len(P)
    rec.update(hidden_max_ratio=max(ratio_hid), D_true_pos=tp, D_false_pos=fpos, D_n_true=n_true,
               D_precision=tp / max(tp + fpos, 1), D_recall=tp / n_true,
               imbalance_min_hidden=min(imb_hidden), imbalance_max_native=max(imb_other))

    if a.build_only:
        n_nonfinite = sum(int((~torch.isfinite(t)).sum()) for p in P
                          for t in [p.W] + [p.factors[-1].weight] + p.factors[-1].biases)
        rec.update(chosen_channels=chosen, nonfinite_weights=n_nonfinite, secs=round(time.time() - t0))
        json.dump(rec, open(os.path.join(a.out_dir, "hidden_lock.json"), "w"), indent=1)
        print(json.dumps({k: v for k, v in rec.items() if k != "chosen_channels"}, indent=1), flush=True)
        return

    # N.33 attacker rule B: rebalance each flagged column to the matrix median (kept for the record)
    factors = []
    for p in P:
        c, m = col_stats(p.W)
        H = p.W.shape[1]
        e = torch.zeros(H, dtype=torch.float64, device=p.W.device)
        for j in flagged[p.name]:
            e[j] = round(math.log2(c[j].item() / m))
            factors.append(a.alpha_exp - int(e[j]))      # N.33.1: correct only for hidden channels
        scale_column(p.W, torch.pow(2.0, -e).to(p.W.dtype))
        scale_factor(p.factors[-1], torch.pow(2.0, e))
    ratio_reb, max_rel_orig = [], 0.0
    for p in P:
        c, m = col_stats(p.W)
        ratio_reb.append(c.max().item() / m)
        W0 = orig[p.name]
        max_rel_orig = max(max_rel_orig, ((p.W.cpu().float() - W0.float()).norm() / W0.float().norm()).item())
    L_reb = window_losses(model, batches, amp_dtype)
    d_reb = max(abs(x - y) for x, y in zip(L_pre, L_reb))
    hist = {str(f): factors.count(f) for f in sorted(set(factors))}
    rec.update(rebalanced_max_ratio=max(ratio_reb), rebalanced_monitor_loss=sum(L_reb) / 16,
               rebalanced_max_abs_diff=d_reb, rebalanced_pass=d_reb <= max(TOL, 2 * det),
               rebalanced_log2_factor_vs_original=hist, rebalanced_rel_dist_to_original=max_rel_orig,
               chosen_channels=chosen, secs=round(time.time() - t0))
    torch.save(model.state_dict(), os.path.join(a.out_dir, "model_rebalanced.pt"))
    json.dump(rec, open(os.path.join(a.out_dir, "hidden_lock.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k != "chosen_channels"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
