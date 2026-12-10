"""Functional movement of the 32 locked matrices (AUDIT N.28 F1). CPU only.

For each of the 32 target matrices, the change in the matrix the network actually applies:
  unlocked run:      dF = W1 - W0
  frozen-C run:      dF = C (W~1 - W~0)        (C checked bit-identical to the lock)
  trainable-C run:   dF = C1 W~1 - C0 W~0
W0 = C0 W~0 from the lock (equals the pretrained weight to ~4e-10 relative). dF is split into the
lock's inflated output subspace U_k (eigenvectors of C0 with eigenvalue ~1/alpha) and its complement.
Reported per matrix, relative to ||W0||_F, and as energy per direction (||P dF||^2 / dim P).

Prediction from the exact frozen-C derivation (N.28): the complement moves as in the unlocked run;
the inflated part is ~1/alpha of it. Writes results/functional_movement.csv.

    python scripts/diag/functional_movement.py
"""
import csv, os, sys, time
import torch

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/results/"
LOCK = R + "lock_evo2_a100000/model_specdef.pt"
RUNS = ([("L1 unlocked", s, f"evo2_L1_unlocked_s{s}_unlocked") for s in (42, 43, 44)] +
        [(f"{lv} {arm}", s, f"evo2_{lv}_{arm}_s{s}_locked")
         for lv in ("L1", "L2") for arm in ("frozenC", "trainC") for s in (42, 43, 44)])
torch.set_num_threads(int(os.environ.get("NT", "32")))


def ld(p):
    return torch.load(p, map_location="cpu", mmap=True, weights_only=False)


def main():
    t0 = time.time()
    lk = ld(LOCK)
    pre = sorted({k[:-len(".comp.weight")] for k in lk if k.endswith(".comp.weight")})
    assert len(pre) == 32, len(pre)
    base = {}
    for p in pre:
        C0 = lk[p + ".comp.weight"].double(); Wt0 = lk[p + ".linear.weight"].double()
        ev, V = torch.linalg.eigh((C0 + C0.T) / 2)          # C0 = U diag(ratios) U^T, symmetric
        Uk = V[:, ev < 0.5]                                  # the inflated directions (ratio 1/alpha)
        base[p] = (C0, Wt0, C0 @ Wt0, Uk)
    k = base[pre[0]][3].shape[1]
    print(f"lock loaded, k={k}, {time.time()-t0:.0f}s", flush=True)
    out = open(R + "functional_movement.csv", "w", newline="")
    w = csv.writer(out)
    w.writerow(["arm", "seed", "matrix", "rel_total", "rel_inflated", "rel_complement",
                "energy_per_dir_inflated", "energy_per_dir_complement", "C_max_abs_change"])
    for arm, seed, d in RUNS:
        f = R + d + "/model_best.pt"
        if not os.path.exists(f):
            print("missing", f); continue
        sd = ld(f)
        for p in pre:
            C0, Wt0, W0, Uk = base[p]
            if arm.endswith("unlocked"):
                dF = sd[p + ".weight"].double() - W0
                dC = float("nan")
            else:
                C1 = sd[p + ".comp.weight"].double(); Wt1 = sd[p + ".linear.weight"].double()
                dC = float((C1 - C0).abs().max())
                dF = C1 @ Wt1 - W0 if arm.endswith("trainC") else C0 @ (Wt1 - Wt0)
            n0 = float(W0.norm())
            inf = Uk @ (Uk.T @ dF)
            comp = dF - inf
            ni, nc = float(inf.norm()), float(comp.norm())
            w.writerow([arm, seed, p, float(dF.norm()) / n0, ni / n0, nc / n0,
                        ni ** 2 / k, nc ** 2 / (dF.shape[0] - k), dC])
        out.flush()
        print(f"{arm} s{seed} done {time.time()-t0:.0f}s", flush=True)
        del sd
    out.close()


if __name__ == "__main__":
    sys.exit(main())
