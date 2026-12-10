#!/usr/bin/env python
"""Run a repository script with the pure-PyTorch MHA shim installed (Evo-1 only).

    python envs/shims/run_with_shim.py scripts/lock_specdef.py --config configs/lock/alpha300k.yaml

flash-attn has no aarch64 wheel for torch 2.9 + CUDA 12.8, so StripedHyena's attention block
cannot import flash-attn's MHA. The shim (evo1_mha_shim.py) must be installed before StripedHyena
is constructed. It was validated against the published model: pretrained held-out perplexity
3.7206 vs 3.729 reported for Evo-1-8k-base. All Evo-1 results in the paper used it.
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import evo1_mha_shim  # noqa: E402

evo1_mha_shim.install()

os.chdir(REPO)
sys.path.insert(0, REPO)
target = sys.argv[1]
sys.argv = [target] + sys.argv[2:]
runpy.run_path(target if os.path.isabs(target) else os.path.join(REPO, target), run_name="__main__")
