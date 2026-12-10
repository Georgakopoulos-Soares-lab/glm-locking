"""ESM3-open pilot (AUDIT N.96 P2, clarified in N.96.1): pretrained evaluation + one unlocked viral fine-tune.

Sequence track only. Every other track is given at full batch shape with the library's own defaults (structure
mask, pad for ss8/sasa/function/residue annotations, average pLDDT 1, per-residue pLDDT 0, NaN coordinates);
padding is isolated with sequence_id (real tokens 0, pad 1), as the library's attention masks use it.

Metric: masked-token cross-entropy (nats per masked residue). 15% of the residues of each protein (at least 1) are
replaced by <mask>; the positions are drawn from numpy default_rng([seed, protein index]), so every model sees the same
masks. Proteins longer than the crop are cut to a window drawn from the same generator. Per-protein mean over its
masked positions; the set value is the mean over proteins; per-protein losses and genome ids are saved for the
genome-cluster bootstrap.
  monitor : 64 held-out proteins (seed 1234), crop 1,022 aa - best-checkpoint selection
  heldout : every held-out protein (seed 2026), crop 1,022 aa

Training (N.96 + N.96.1): AdamW fp32 states (betas 0.9/0.999, eps 1e-8), lr 1e-5, wd 0, 10% linear warm-up then
constant (the Evo recipe), grad clip 1.0, batch 16 crops of <= 512 aa sampled uniformly over train proteins
(fresh 15% masks each step), 3,000 steps, bf16 autocast over fp32 weights, monitor at step 0 and every 100 steps.

    bash scripts/run.sh esm3 scripts/esm3_pilot.py eval  --tag esm3_pretrained
    bash scripts/run.sh esm3 scripts/esm3_pilot.py train --run_dir results/n96_esm3_unlocked_s42 --seed 42
    bash scripts/run.sh esm3 scripts/esm3_pilot.py eval  --ckpt results/n96_esm3_unlocked_s42/model_best.pt \
        --run_dir results/n96_esm3_unlocked_s42 --which best --tag n96_esm3_unlocked_s42_BEST
--random_init builds the same architecture with random weights (code-path check only; writes nothing to results/).
"""
import argparse, csv, json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = f"{ROOT}/data/esm3"
MASK_FRAC = 0.15
GATE_NATS = 0.002


def read_prot(p):
    out, hdr = [], None
    for line in open(p):
        line = line.strip()
        if line.startswith(">"):
            hdr = line[1:]
        elif line:
            pid, g = hdr.split()[0], hdr.split("genome=")[1]
            out.append((pid, g, line))
    return out


def build_model(random_init):
    from esm.models.esm3 import ESM3
    from esm.utils.constants.models import ESM3_OPEN_SMALL
    if random_init:
        from esm.pretrained import (ESM3_structure_encoder_v0, ESM3_structure_decoder_v0,
                                    ESM3_function_decoder_v0)
        from esm.tokenization import get_esm3_model_tokenizers
        torch.manual_seed(0)
        m = ESM3(d_model=1536, n_heads=24, v_heads=256, n_layers=48,
                 structure_encoder_fn=ESM3_structure_encoder_v0, structure_decoder_fn=ESM3_structure_decoder_v0,
                 function_decoder_fn=ESM3_function_decoder_v0, tokenizers=get_esm3_model_tokenizers(ESM3_OPEN_SMALL))
    else:
        m = ESM3.from_pretrained(ESM3_OPEN_SMALL, device=torch.device("cpu"))   # cpu: stays fp32
    m = m.float().cuda()
    return m


def prepare_lock(model, a, stage):
    """AUDIT N.97: build the released lock (deterministic from the pretrained weights) and apply the attacker's
    intervention. stage 'eval': lock structure, optional canonicalisation, then the caller loads the checkpoint, then
    optional fusion / bf16 rounding (see finish_eval_lock). stage 'train': lock, then the attack."""
    from src.esm3_lock import build_locked, freeze, canonicalise
    info = build_locked(model, getattr(a, "lock", "none"), getattr(a, "level", "L1"))
    att = getattr(a, "attack", "naive")
    if stage == "train":
        if att == "frozenC":
            info["frozen_params"] = freeze(model, "C")
        elif att == "freeze48":
            info["frozen_params"] = freeze(model, "pairs")
        elif att == "canon":
            info["canon_moved_channels"] = canonicalise(model)
        else:
            assert att == "naive", att
        info["attack"] = att
    elif getattr(a, "canon", False):
        info["canon_moved_channels"] = canonicalise(model)
    print(f"[lock] {info}", flush=True)
    return info


def finish_eval_lock(model, a, info):
    from src.esm3_lock import fuse_specdef
    if getattr(a, "fuse", False):
        info["fused_pairs"] = fuse_specdef(model)
    if getattr(a, "round_bf16", False):
        with torch.no_grad():
            for q in model.parameters():
                q.data = q.data.to(torch.bfloat16).to(q.dtype)
        info["round_bf16"] = True
    print(f"[lock] eval-time: {info}", flush=True)
    return info


def seq_forward(model, tok):
    """Sequence-only forward at full batch shape; returns sequence logits (B, L, V)."""
    from esm.utils.constants import esm3 as C
    B, L = tok.shape
    dev = tok.device
    full = lambda shape, v, dt=torch.long: torch.full(shape, v, dtype=dt, device=dev)
    out = model.forward(
        sequence_tokens=tok,
        structure_tokens=full((B, L), C.STRUCTURE_MASK_TOKEN),
        ss8_tokens=full((B, L), C.SS8_PAD_TOKEN),
        sasa_tokens=full((B, L), C.SASA_PAD_TOKEN),
        function_tokens=full((B, L, 8), C.INTERPRO_PAD_TOKEN),
        residue_annotation_tokens=full((B, L, 16), C.RESIDUE_PAD_TOKEN),
        average_plddt=full((B, L), 1.0, torch.float),
        per_res_plddt=full((B, L), 0.0, torch.float),
        structure_coords=full((B, L, 3, 3), float("nan"), torch.float),
        chain_id=full((B, L), 0),
        sequence_id=(tok == C.SEQUENCE_PAD_TOKEN).long(),
    )
    return out.sequence_logits


class Encoder:
    def __init__(self, model):
        t = model.tokenizers.sequence
        self.t, self.mask, self.pad = t, t.mask_token_id, t.pad_token_id

    def ids(self, s):
        return self.t.encode(s, add_special_tokens=True)          # <cls> residues <eos>

    def batch(self, items):
        """items: list of (residue string, masked residue positions or None). Returns tokens, targets (-100 = ignore)."""
        L = max(len(s) for s, _ in items) + 2
        tok = torch.full((len(items), L), self.pad, dtype=torch.long)
        tgt = torch.full((len(items), L), -100, dtype=torch.long)
        for b, (s, pos) in enumerate(items):
            ids = torch.tensor(self.ids(s))
            tok[b, :len(ids)] = ids
            p = torch.as_tensor(pos) + 1                           # +1 for <cls>
            tgt[b, p] = ids[p]
            tok[b, p] = self.mask
        return tok.cuda(), tgt.cuda()


def fixed_items(prots, seed, crop):
    """Deterministic crop + mask positions per protein (numpy generator keyed on [seed, index])."""
    items = []
    for i, (_, _, s) in enumerate(prots):
        r = np.random.default_rng([seed, i])
        if len(s) > crop:
            o = int(r.integers(0, len(s) - crop + 1)); s = s[o:o + crop]
        k = max(1, int(round(MASK_FRAC * len(s))))
        items.append((s, np.sort(r.choice(len(s), size=k, replace=False))))
    return items


@torch.no_grad()
def eval_items(model, enc, items, max_tokens=8192):
    model.eval()
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    loss = [None] * len(items)
    i = 0
    while i < len(order):
        L = len(items[order[i]][0]) + 2
        j = i
        while j < len(order) and (j - i + 1) * (len(items[order[j]][0]) + 2) <= max_tokens:
            j += 1
        j = max(j, i + 1)
        idx = order[i:j]
        tok, tgt = enc.batch([items[k] for k in idx])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = seq_forward(model, tok)
        ce = F.cross_entropy(logits.float().transpose(1, 2), tgt, ignore_index=-100, reduction="none")
        m = (tgt != -100).float()
        per = (ce * m).sum(1) / m.sum(1)
        for k, v in zip(idx, per.tolist()):
            loss[k] = v
        i = j
    return loss


def genome_draw(prots, rng):
    """AUDIT N.98: genome uniformly, then one of its proteins with probability proportional to length (Evo-2 style)."""
    by = {}
    for i, (_, g, s) in enumerate(prots):
        by.setdefault(g, []).append(i)
    genomes = sorted(by)
    weights = {g: [len(prots[i][2]) for i in by[g]] for g in genomes}
    def draw():
        g = rng.choice(genomes)
        return rng.choices(by[g], weights=weights[g])[0]
    return draw


def sets(held, sampling="protein"):
    rng = random.Random(1234)
    if sampling == "genome":            # AUDIT N.98: monitor drawn genome-uniformly, no repeats
        draw, chosen = genome_draw(held, rng), []
        while len(chosen) < 64:
            i = draw()
            if i not in chosen:
                chosen.append(i)
        mon = sorted(chosen)
    else:
        mon = sorted(rng.sample(range(len(held)), 64))
    return {"monitor": ([held[i] for i in mon], 1234, mon), "heldout": (held, 2026, list(range(len(held))))}


def genome_weighted(prots, items, losses):
    """AUDIT N.98: mean over genomes of the genome's pooled masked-token CE (sum CE over masked residues / count)."""
    num, den = {}, {}
    for (_, g, _s), (_c, pos), l in zip(prots, items, losses):
        k = len(pos); num[g] = num.get(g, 0.0) + l * k; den[g] = den.get(g, 0) + k
    return float(np.mean([num[g] / den[g] for g in num]))


def cmd_eval(a):
    t0 = time.time()
    model = build_model(a.random_init)
    info = prepare_lock(model, a, "eval")
    if a.ckpt != "NONE":
        sd = torch.load(a.ckpt, map_location="cuda")
        model.load_state_dict(sd, strict=True)
    info = finish_eval_lock(model, a, info)
    enc = Encoder(model)
    held = read_prot(f"{DATA}/viral_prot_heldout.fasta")
    rec = dict(tag=a.tag, ckpt=a.ckpt, which=a.which, random_init=a.random_init, lock=info)
    per = {}
    for name, (prots, seed, idx) in sets(held, getattr(a, "sampling", "protein")).items():
        if a.only_monitor and name != "monitor":
            continue
        its = fixed_items(prots, seed, 1022)
        ls = eval_items(model, enc, its)
        m = float(np.mean(ls))
        rec[name] = dict(n=len(ls), loss=m, ppl=math.exp(m), n_nonfinite=int(sum(not math.isfinite(x) for x in ls)),
                         loss_gw=genome_weighted(prots, its, ls))
        per[name] = dict(seed=seed, index=idx, genome=[p[1] for p in prots], loss=ls, n_mask=[len(p) for _, p in its])
        print(f"[{a.tag}] {name:<8} n={len(ls):<5} loss={m:.5f} ppl={math.exp(m):.4f}", flush=True)
        if name == "monitor" and a.run_dir:
            rows = [r for r in csv.DictReader(open(os.path.join(a.run_dir, "metrics.csv")))]
            trained = [r for r in rows if int(r["step"]) >= 1]        # AUDIT N.97.2: best TRAINED checkpoint
            r = min(trained, key=lambda r: float(r["monitor_loss"])) if a.which == "best" else rows[-1]
            exp = float(r["monitor_loss"])
            rec["gate"] = dict(logged_loss=exp, logged_step=int(r["step"]), diff=m - exp, passed=abs(m - exp) <= GATE_NATS)
            print(f"[{a.tag}] GATE {'PASS' if rec['gate']['passed'] else 'FAIL'} {rec['gate']}", flush=True)
    rec["secs"] = round(time.time() - t0)
    if a.random_init:
        print("[random_init] code-path check only; nothing written to results/", flush=True); return
    os.makedirs(a.perprot_dir, exist_ok=True)
    json.dump(per, open(os.path.join(a.perprot_dir, f"{a.tag}.json"), "w"))
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def cmd_train(a):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    os.makedirs(a.run_dir, exist_ok=True)
    model = build_model(a.random_init)
    lock_info = prepare_lock(model, a, "train")
    enc = Encoder(model)
    train = read_prot(f"{DATA}/viral_prot_train.fasta")
    held = read_prot(f"{DATA}/viral_prot_heldout.fasta")
    mon_prots, mon_seed, mon_idx = sets(held, a.sampling)["monitor"]
    gdraw = genome_draw(train, rng_g := random.Random(a.seed + 7919)) if a.sampling == "genome" else None
    mon_items = fixed_items(mon_prots, mon_seed, 1022)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    warm = int(a.steps * 0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 1.0)
    n_train_res = sum(len(s) for *_, s in train)
    print(f"[train] {len(train)} proteins, {n_train_res} residues; {sum(p.numel() for p in params):,} trainable params; "
          f"steps {a.steps} x batch {a.batch} (micro {a.micro}) x crop {a.crop}; lr {a.lr}; warm-up {warm} then constant; clip 1.0", flush=True)
    json.dump(dict(monitor=dict(seed=mon_seed, index=mon_idx)), open(os.path.join(a.run_dir, "eval_windows.json"), "w"))
    fcsv = open(os.path.join(a.run_dir, "metrics.csv"), "w", newline="")
    w = csv.writer(fcsv); w.writerow(["step", "train_loss", "monitor_loss", "monitor_ppl", "grad_norm", "lr", "elapsed_s"])
    rng = random.Random(a.seed)
    best, t0, tl, gn = float("inf"), time.time(), float("nan"), float("nan")
    nan_skips = 0

    def monitor(step):
        nonlocal best
        m = float(np.mean(eval_items(model, enc, mon_items)))
        w.writerow([step, f"{tl:.5f}", f"{m:.6f}", f"{math.exp(m):.4f}", f"{gn:.4f}", f"{sched.get_last_lr()[0]:.3e}",
                    f"{time.time() - t0:.1f}"]); fcsv.flush()
        print(f"[step {step}] train {tl:.4f} monitor {m:.5f} (ppl {math.exp(m):.3f}) gn {gn:.3f} "
              f"{time.time() - t0:.0f}s", flush=True)
        # AUDIT N.97.2: as Evo-2 Methods, the best checkpoint is the best TRAINED checkpoint (step >= 1); the
        # step-0 (pre-update) monitor value is logged but never selected.
        if step >= 1 and m < best and not a.random_init:
            best = m; torch.save(model.state_dict(), os.path.join(a.run_dir, "model_best.pt"))
        elif step >= 1 and m < best:
            best = m
        model.train()

    model.train(); monitor(0)
    for step in range(1, a.steps + 1):
        items = []
        for _ in range(a.batch):
            s = train[gdraw()][2] if gdraw else rng.choice(train)[2]
            if len(s) > a.crop:
                o = rng.randint(0, len(s) - a.crop); s = s[o:o + a.crop]
            k = max(1, int(round(MASK_FRAC * len(s))))
            items.append((s, sorted(rng.sample(range(len(s)), k))))
        # Gradient accumulation over micro-batches (memory: the first block's 256-head geometric attention keeps
        # B x H x L x L x 3 intermediates). Each micro-batch's summed CE is divided by the masked count of the
        # whole batch, so the gradient equals that of the full-batch token-weighted mean.
        n_mask = sum(len(p) for _, p in items)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for k in range(0, a.batch, a.micro):
            tok, tgt = enc.batch(items[k:k + a.micro])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = seq_forward(model, tok)
            lsum = F.cross_entropy(logits.float().transpose(1, 2), tgt, ignore_index=-100, reduction="sum")
            (lsum / n_mask).backward()
            tot += lsum.item()
        loss = torch.tensor(tot / n_mask)
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if not math.isfinite(loss.item()) or not math.isfinite(gn):
            # AUDIT N.97: as Evo finetune.py, a non-finite step is skipped (no optimiser or schedule step).
            nan_skips += 1
            print(f"[NaN skip] step {step} loss {loss.item()} gn {gn}", flush=True)
            opt.zero_grad(set_to_none=True)
        else:
            opt.step(); sched.step()
        tl = loss.item()
        if step % a.monitor_every == 0 or step == a.steps:
            monitor(step)
    if not a.random_init:
        torch.save(model.state_dict(), os.path.join(a.run_dir, "model_finetuned.pt"))
    fcsv.close()
    open(os.path.join(a.run_dir, "run_summary.txt"), "w").write(
        f"ESM3-open pilot (N.96 P2)\nrandom_init={a.random_init}\nsteps={a.steps} batch={a.batch} crop={a.crop} lr={a.lr}\n"
        f"train proteins={len(train)} residues={n_train_res}\nresidue positions seen={a.steps * a.batch * a.crop} (upper bound)\n"
        f"sampling={a.sampling}\nbest monitor loss={best:.6f}\nelapsed_s={time.time() - t0:.0f}\nnan_skips={nan_skips}\nlock={lock_info}\n")
    print(f"[train] done; best monitor {best:.5f}; peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("eval")
    e.add_argument("--ckpt", default="NONE"); e.add_argument("--tag", required=True)
    e.add_argument("--which", default="ref", choices=["ref", "best", "last"]); e.add_argument("--run_dir", default="")
    e.add_argument("--out", default="results/n96_esm3_pilot.jsonl"); e.add_argument("--perprot_dir", default="results/n96_esm3_perprot")
    e.add_argument("--random_init", action="store_true"); e.add_argument("--only_monitor", action="store_true")
    for x in (e,):
        x.add_argument("--fuse", action="store_true"); x.add_argument("--canon", action="store_true")
        x.add_argument("--round_bf16", action="store_true")
    t = sp.add_parser("train")
    t.add_argument("--run_dir", required=True); t.add_argument("--seed", type=int, default=42)
    t.add_argument("--lr", type=float, default=1e-5); t.add_argument("--steps", type=int, default=3000)
    t.add_argument("--batch", type=int, default=16); t.add_argument("--crop", type=int, default=512)
    t.add_argument("--monitor_every", type=int, default=100); t.add_argument("--micro", type=int, default=4); t.add_argument("--random_init", action="store_true")
    for x in (e, t):   # AUDIT N.98
        x.add_argument("--sampling", default="protein", choices=["protein", "genome"])
    for x in (e, t):   # AUDIT N.97
        x.add_argument("--lock", default="none", choices=["none", "specdef", "compfree"])
        x.add_argument("--level", default="L1", choices=["L1", "L2"])
    t.add_argument("--attack", default="naive", choices=["naive", "frozenC", "freeze48", "canon"])
    a = ap.parse_args()
    if a.random_init and getattr(a, "run_dir", "").startswith("results"):
        raise SystemExit("--random_init must not write under results/")
    cmd_eval(a) if a.cmd == "eval" else cmd_train(a)


if __name__ == "__main__":
    main()
