"""Canonicalize the per-channel rescaling symmetries by balancing (AUDIT N.33.1, attacker H2c / rule B'; Evo-1 N.41).

For every channel j of the 32 locked-type pairs (channel_layout.pairs; no detection step), the channel's
output is multilinear in column j of the locked-type matrix and its factor rows (Hyena: x2, x1, v; attention:
V). Each is rescaled by a power of two so their norms are equal: exponents sum to zero, rounding is
floor(x + 0.5) (consistent under integer shifts), and a factor's biases move with its row. Channels with a
zero-norm factor are left alone. The result depends only on the per-channel products, which any per-channel
gauge (e.g. the hidden lock) leaves unchanged, so canonical(hidden) should equal canonical(pretrained).

Gates: HC1 canonical(hidden) == canonical(pretrained) for every modified tensor (torch.equal); HC2 the
monitor losses equal pretrained within 1e-5 nats. Writes canonical.json and, unless --no_save,
model_canonical.pt (canonical(hidden)).

    bash scripts/run.sh evo2 scripts/diag/canonicalize.py --hidden results/lock_evo2_hidden/model_hidden.pt
    bash scripts/run.sh evo1 scripts/diag/canonicalize.py --model_family evo1 \
        --hidden results/lock_evo1_hidden_a32/model_hidden.pt --out_dir results/lock_evo1_hidden_a32 --no_save
"""
import argparse, json, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils import load_sequences, build_fixed_eval_batches, get_amp_settings
from scripts.diag.channel_layout import pairs, scale_column, scale_factor, log2_norms
from scripts.diag.hidden_lock import load, window_losses

TOL = 1e-5


@torch.no_grad()
def canonicalize(model, family):
    stats = []
    for p in pairs(model, family):
        L = log2_norms(p)                                   # (1 + n_factors, H): column, then factor rows
        ok = torch.isfinite(L).all(0)
        e = L.mean(0, keepdim=True) - L                     # real exponents, sum 0 per channel
        r = torch.floor(e + 0.5)
        r[-1] = -r[:-1].sum(0)                              # integer exponents summing to 0
        r[:, ~ok] = 0
        s = torch.pow(2.0, r)
        scale_column(p.W, s[0].to(p.W.dtype))
        for f, si in zip(p.factors, s[1:]):
            scale_factor(f, si)
        stats.append(dict(name=p.name, min_exp=int(r.min()), max_exp=int(r.max()), n_skipped=int((~ok).sum())))
    return stats


def snapshot(model, family):
    out = {}
    for p in pairs(model, family):
        out[p.name + ".W"] = p.W.detach().clone().cpu()
        f = p.factors[0]
        out[p.name + ".factor_weight"] = f.weight.detach().clone().cpu()
        for i, b in enumerate(f.biases):
            out[p.name + f".factor_bias{i}"] = b.detach().clone().cpu()
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_family", default="evo2", choices=["evo2", "evo1"])
    ap.add_argument("--hidden", default="results/lock_evo2_hidden/model_hidden.pt")
    ap.add_argument("--out_dir", default="results/lock_evo2_hidden")
    ap.add_argument("--no_save", action="store_true", help="gates only, do not write model_canonical.pt")
    a = ap.parse_args()
    t0 = time.time()
    model, tok = load(a.model_family)
    amp_dtype, _ = get_amp_settings()
    val = load_sequences("data/attack_heldout.fasta", 1024)
    batches, _ = build_fixed_eval_batches(tok, val, 16, 1, 1024, "cuda", seed=1234)
    L_pre = window_losses(model, batches, amp_dtype)
    st_pre = canonicalize(model, a.model_family)
    can_pre = snapshot(model, a.model_family)
    L_cpre = window_losses(model, batches, amp_dtype)
    missing, unexpected = model.load_state_dict(torch.load(a.hidden, map_location="cpu"), strict=False)
    st_hid = canonicalize(model, a.model_family)
    can_hid = snapshot(model, a.model_family)
    L_chid = window_losses(model, batches, amp_dtype)
    diff = [k for k in can_pre if not torch.equal(can_pre[k], can_hid[k])]
    d_pre = max(abs(x - y) for x, y in zip(L_pre, L_cpre))
    d_hid = max(abs(x - y) for x, y in zip(L_pre, L_chid))
    rec = dict(model_family=a.model_family, hidden=a.hidden, HC1_identical=not diff, HC1_differing=diff[:10],
               n_tensors=len(can_pre), HC2_max_abs_diff_canonical_pretrained=d_pre,
               HC2_max_abs_diff_canonical_hidden=d_hid, HC2_pass=max(d_pre, d_hid) <= TOL,
               load_missing=len(missing), load_unexpected=len(unexpected),
               exponent_range_pretrained=[min(s["min_exp"] for s in st_pre), max(s["max_exp"] for s in st_pre)],
               exponent_range_hidden=[min(s["min_exp"] for s in st_hid), max(s["max_exp"] for s in st_hid)],
               skipped_channels=sum(s["n_skipped"] for s in st_pre), per_pair=st_hid, secs=None)
    if not a.no_save:
        torch.save(model.state_dict(), os.path.join(a.out_dir, "model_canonical.pt"))
    rec["secs"] = round(time.time() - t0)
    json.dump(rec, open(os.path.join(a.out_dir, "canonical.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k != "per_pair"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
