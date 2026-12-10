#!/usr/bin/env python3
"""Execute one stage manifest of the paper's pipeline.

Each manifest line is ``<id> <env> <needs> <command>`` (tab-separated): the job runs as
``bash scripts/run.sh <env> <command>`` from the repository root. ``needs`` lists job ids
(comma-separated, ``-`` for none) that must have finished first, in this or an earlier stage.

A finished job leaves ``logs/<stage>/<id>.done``; finished jobs are skipped, so a stage can be
re-run after an interruption. Logs go to ``logs/<stage>/<id>.log``.

Local, on the GPUs of one machine (one job per GPU at a time):
    python pipelines/run_stage.py pipelines/manifests/02_finetune.tsv --gpus 0,1,2,3
    python pipelines/run_stage.py pipelines/manifests/04_classifiers_evo.tsv --gpus 0-7 --only 'evo2_pretrained'
    python pipelines/run_stage.py pipelines/manifests/02_finetune.tsv --dry-run

On a SLURM cluster (one array task per manifest line; see pipelines/slurm_array.sh):
    python pipelines/run_stage.py pipelines/manifests/02_finetune.tsv --count
    sbatch --array=0-177 pipelines/slurm_array.sh pipelines/manifests/02_finetune.tsv
    # each task runs:  python pipelines/run_stage.py <manifest> --index $SLURM_ARRAY_TASK_ID
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(REPO, "logs")


def read_manifest(path):
    jobs = []
    for ln in open(path):
        if not ln.strip() or ln.startswith("#"):
            continue
        jid, env, needs, cmd = ln.rstrip("\n").split("\t", 3)
        jobs.append(dict(id=jid, env=env, needs=[] if needs == "-" else needs.split(","), cmd=cmd))
    return jobs


def stage_name(path):
    return os.path.splitext(os.path.basename(path))[0]


def is_done(jid):
    return bool(glob.glob(os.path.join(LOGS, "*", f"{jid}.done")))


def parse_gpus(spec):
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def launch(job, stage, gpu=None):
    d = os.path.join(LOGS, stage)
    os.makedirs(d, exist_ok=True)
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    argv = ["bash", os.path.join(REPO, "scripts", "run.sh"), job["env"]] + job["cmd"].split()
    log = open(os.path.join(d, f"{job['id']}.log"), "a")
    log.write(f"### {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(argv)}\n")
    log.flush()
    return subprocess.Popen(argv, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)


def finish(job, stage, rc):
    if rc == 0:
        open(os.path.join(LOGS, stage, f"{job['id']}.done"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    print(f"[{'done' if rc == 0 else f'FAILED rc={rc}'}] {job['id']}", flush=True)
    return rc == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("--gpus", default=os.environ.get("GPUS", "0"), help="GPU ids, e.g. 0,1,2 or 0-7")
    ap.add_argument("--only", default="", help="regular expression on job ids")
    ap.add_argument("--dry-run", action="store_true", help="print the commands; run nothing")
    ap.add_argument("--count", action="store_true", help="print the number of jobs (for SLURM arrays)")
    ap.add_argument("--index", type=int, default=None, help="run only job number INDEX (0-based), e.g. a SLURM array task")
    ap.add_argument("--force", action="store_true", help="re-run jobs that are already done")
    a = ap.parse_args()

    stage = stage_name(a.manifest)
    jobs = read_manifest(a.manifest)
    if a.only:
        jobs = [j for j in jobs if re.search(a.only, j["id"])]
    if a.count:
        print(len(jobs)); return 0
    if a.dry_run:
        for j in jobs:
            print(f"{j['id']}\t[needs: {','.join(j['needs']) or '-'}]\tbash scripts/run.sh {j['env']} {j['cmd']}")
        return 0

    if a.index is not None:                         # one job (SLURM array task): GPU chosen by the scheduler
        j = jobs[a.index]
        if is_done(j["id"]) and not a.force:
            print(f"[skip, done] {j['id']}"); return 0
        missing = [n for n in j["needs"] if not is_done(n)]
        if missing:
            print(f"[blocked] {j['id']} needs {missing}", file=sys.stderr); return 3
        return 0 if finish(j, stage, launch(j, stage).wait()) else 1

    todo = [j for j in jobs if a.force or not is_done(j["id"])]
    ids = {j["id"] for j in todo}
    free, running, failed = parse_gpus(a.gpus), {}, []
    print(f"{stage}: {len(todo)} of {len(jobs)} jobs to run on GPUs {free}", flush=True)
    while todo or running:
        for gpu, (j, p) in list(running.items()):
            rc = p.poll()
            if rc is not None:
                del running[gpu]; free.append(gpu)
                if not finish(j, stage, rc):
                    failed.append(j["id"])
        for j in list(todo):
            if not free:
                break
            need = [n for n in j["needs"] if not is_done(n)]
            if any(n in failed for n in j["needs"]):
                todo.remove(j); failed.append(j["id"]); print(f"[skipped: dependency failed] {j['id']}", flush=True)
                continue
            if need and not any(n in ids for n in need):   # waits on another stage that has not run
                todo.remove(j); failed.append(j["id"])
                print(f"[blocked] {j['id']} needs {need} (run the earlier stage first)", flush=True)
                continue
            if need:
                continue
            gpu = free.pop(0); todo.remove(j)
            print(f"[start gpu {gpu}] {j['id']}", flush=True)
            running[gpu] = (j, launch(j, stage, gpu))
        time.sleep(5)
    print(f"{stage}: finished; {len(failed)} failed{': ' + ', '.join(failed) if failed else ''}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
