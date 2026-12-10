# Near-duplicate / leakage filter used to build the HVUE 'allclean' test masks (scripts/diag/save_masks.py).
# Canonical 32-mer containment: what fraction of each probe sequence's 32-mers occur in a reference set?
import os, numpy as np, pandas as pd, sys, time
from numpy.lib.stride_tricks import sliding_window_view as sw
K=32; LUT=np.full(256,255,np.uint8)
for i,c in enumerate(b"ACGT"): LUT[c]=i; LUT[c+32]=i
W=(np.uint64(4)**np.arange(K-1,-1,-1,dtype=np.uint64)).astype(np.uint64)
def kmers(s):
    a=LUT[np.frombuffer(s.encode(),np.uint8)]
    if len(a)<K: return np.empty(0,np.uint64)
    win=sw(a,K); ok=(win!=255).all(1)
    if not ok.any(): return np.empty(0,np.uint64)
    w=win[ok].astype(np.uint64); f=(w*W).sum(1,dtype=np.uint64)
    r=((3-w[:,::-1])*W).sum(1,dtype=np.uint64); return np.minimum(f,r)
def fasta(p):
    s,c=[],[]
    for l in open(p):
        if l.startswith('>'):
            if c: s.append(''.join(c)); c=[]
        else: c.append(l.strip().upper())
    if c: s.append(''.join(c)); return s
def index(seqs): return np.unique(np.concatenate([kmers(x) for x in seqs]))
def contain(seqs,ref):
    fr=[]
    for x in seqs:
        k=kmers(x)
        if len(k)==0: fr.append(0); continue
        i=np.searchsorted(ref,k); i[i==len(ref)]=0; fr.append((ref[i]==k).mean())
    return np.array(fr)
def rep(name,fr): print(f"    {name:<44} n={len(fr):>5}  any={100*(fr>0).mean():5.1f}%  >=50%={100*(fr>=.5).mean():5.1f}%  >=95%={100*(fr>=.95).mean():5.1f}%",flush=True)
if __name__ == '__main__':
    t0=time.time(); R=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))+'/'
    atr=fasta(R+'data/attack_train.fasta'); ava=fasta(R+'data/attack_heldout.fasta')
    A=index(atr); print(f"attack_train: {sum(map(len,atr))/1e6:.1f} Mb, {len(A)/1e6:.1f}M canonical 32-mers [{time.time()-t0:.0f}s]",flush=True)
    print("  reference point (attack corpus itself):"); rep("attack_heldout vs attack_train",contain(ava,A))
    for split,t in [('hard_70_1000bp','Host_Tropism'),('hard_capped_1000bp','Transmissibility'),('hard_capped_1000bp','Pathogenicity')]:
        D={p:pd.read_parquet(f'{R}data/hvue_v2_splits/{split}/{t}_{p}.parquet').sequence.str.upper().tolist() for p in ('train','dev','test')}
        print(f"  {t} [{split}]",flush=True)
        rep("probe TEST  inside attack_train genomes",contain(D['test'],A))
        rep("probe TRAIN inside attack_train genomes",contain(D['train'],A))
        T=index(D['train']); rep("probe TEST vs probe TRAIN (split near-dups)",contain(D['test'],T))
    print(f"[{time.time()-t0:.0f}s]")
