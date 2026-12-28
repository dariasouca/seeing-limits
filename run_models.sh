#!/bin/bash
# Two processes per model, two threads each; suits 4 cores and 15 GB of memory.
cd "$(dirname "$0")"
export PYTHONPATH=. HF_HOME=$PWD/data/hf OMP_NUM_THREADS=2
for m in Qwen/Qwen3-VL-2B-Instruct HuggingFaceTB/SmolVLM-500M-Instruct; do
  for i in 0 1; do .venv/bin/python -m seeing_limits.evaluate hf:$m --shard $i/2 & done
  wait
done
