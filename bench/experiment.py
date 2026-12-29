#!/usr/bin/env python3
"""Start the Spark 1 Qwen4 TensorFold container from the saved baseline snapshot,
with optional environment or command overrides, then wait until it is ready.

Usage:
  python3 experiment.py --name baseline
  python3 experiment.py --name draft12 --env TF_FLASHNEXT_DRAFTS=12 --env TF_MTP_TREES=1
  python3 experiment.py --name dflash2 --arg-override ...
"""
import argparse, json, os, subprocess, sys, time, urllib.request
from pathlib import Path

SNAP = Path.home() / "spark-ultra/backup/qwen4.container.json"
NAME = "qwen4-35b-a3b-fp8"
URL = "http://127.0.0.1:8888/v1/models"

def run(cmd, check=False):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if check and p.returncode != 0:
        raise SystemExit(f"command failed: {' '.join(cmd)}\n{p.stdout[-2000:]}")
    return p.stdout

def wait_ready(timeout=360):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(URL, timeout=2) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(2)
    logs = run(["docker", "logs", "--tail", "40", NAME])
    raise SystemExit(f"timeout waiting for {URL}\n{logs[-3000:]}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="experiment")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--replace-arg", action="append", default=[], help="old=new for a Cmd element")
    ap.add_argument("--remove-arg", action="append", default=[], help="remove Cmd element by exact value or prefix old=")
    ap.add_argument("--add-arg", action="append", default=[])
    ap.add_argument("--no-restart", action="store_true")
    ap.add_argument("--timeout", type=int, default=360)
    args = ap.parse_args()

    data = json.loads(SNAP.read_text())[0]
    cfg = data["Config"]
    image = cfg["Image"]
    entry = cfg.get("Entrypoint") or ["tensorfold-native"]
    cmd = list(cfg.get("Cmd") or [])
    env = list(cfg.get("Env") or [])
    mounts = data.get("Mounts") or []

    envd = {}
    order = []
    for e in env:
        k, _, v = e.partition("=")
        if k not in envd:
            order.append(k)
        envd[k] = v
    for e in args.env:
        k, _, v = e.partition("=")
        if k not in envd:
            order.append(k)
        envd[k] = v

    # Apply Cmd edits. --replace-arg old=new replaces one occurrence.
    for spec in args.replace_arg:
        old, _, new = spec.partition("=")
        for i, x in enumerate(cmd):
            if x == old:
                cmd[i] = new
                break
        else:
            raise SystemExit(f"arg not found to replace: {old}")
    for spec in args.remove_arg:
        if "=" in spec:
            prefix, _, _ = spec.partition("=")
            cmd = [x for x in cmd if x != prefix]
        else:
            cmd = [x for x in cmd if x != spec]
    cmd.extend(args.add_arg)

    if not args.no_restart:
        run(["docker", "stop", "-t", "30", NAME])
        run(["docker", "rm", "-f", NAME])

    dr = ["docker", "run", "-d", "--name", NAME, "--gpus", "all", "--ipc=host",
          "--network", "host", "--restart", "unless-stopped", "--entrypoint", entry[0]]
    for m in mounts:
        src, dst = m["Source"], m["Destination"]
        mode = "ro" if not m.get("RW", True) else "rw"
        dr += ["-v", f"{src}:{dst}:{mode}"]
    for k in order:
        dr += ["-e", f"{k}={envd[k]}"]
    dr += [image] + cmd
    out = run(dr, check=True).strip()
    print(f"started {args.name}: container {out[:12]}")

    elapsed = wait_ready(args.timeout)
    print(f"ready in {elapsed:.1f}s")
    # Print concise config fingerprint, no secrets.
    keep = {k: envd.get(k) for k in ["TF_FLASHNEXT_DRAFTS", "TF_FLASHNEXT_DRAFTS_GREEDY", "TF_FLASHNEXT_CONFIDENCE", "TF_MTP_TREES", "TF_FLASHNEXT_DRAFT_HEAD", "TF_FLASHNEXT_DECODE_GRAPH", "TF_FLASHNEXT_GREEDY_WIDE", "TF_FLASHNEXT_WINDOW_CHECK", "TF_FLASHNEXT_CHUNK", "TENSORFOLD_PREFILL_SHARE"] if k in envd}
    print("env:", json.dumps(keep, sort_keys=True))
    print("drafter:", "DFlash2" if any("--drafter" == x for x in cmd) else "MTP")

if __name__ == "__main__":
    main()
