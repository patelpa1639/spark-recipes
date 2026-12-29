#!/usr/bin/env bash
# Read-only preflight for KernelForge on Spark 1. Run on Spark 1. Changes nothing.
set -euo pipefail

echo "== host =="
hostname
uname -m
python3 --version

echo "== docker =="
docker --version
docker info --format 'ServerVersion={{.ServerVersion}}'

echo "== cuda / nvcc =="
readlink -f /usr/local/cuda
/usr/local/cuda/bin/nvcc --version | tail -2
test -x /usr/local/cuda/bin/compute-sanitizer && echo "compute-sanitizer: present" || echo "compute-sanitizer: MISSING"

echo "== required image =="
if docker image inspect nvcr.io/nvidia/pytorch:26.07-py3 >/dev/null 2>&1; then
  docker image inspect nvcr.io/nvidia/pytorch:26.07-py3 \
    --format 'image=present arch={{.Architecture}} os={{.Os}} size={{.Size}}'
else
  echo "image=MISSING nvcr.io/nvidia/pytorch:26.07-py3"
fi

echo "== resources =="
df -h /home/pranav /tmp | tail -3
free -h

echo "== GPU containers =="
docker ps --format '{{.Names}}\t{{.Image}}\t{{.Status}}' | grep -E 'qwen4|alfred|echo' || true

echo "== GPU state =="
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>/dev/null || nvidia-smi

echo "== TensorFold health =="
curl -sS --max-time 5 http://127.0.0.1:8888/health | head -c 400 || true
echo

echo "== kernelforge checkout =="
if [ -d /home/pranav/kernelforge ]; then
  echo "repo=present"
  cd /home/pranav/kernelforge
  python3 -m kernelforge --help | head -8
else
  echo "repo=absent (sync it before the window)"
fi

echo "== remote workdir =="
ls -la /home/pranav/kernelforge-remote 2>/dev/null || echo "no /home/pranav/kernelforge-remote yet"
