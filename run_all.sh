#!/bin/sh
# Every experiment in the report: 8 datasets, first 10 incoming tasks each.
# Real agent runs: baseline and content. The task and both configs are derived from them by
# replay.py (exact, see its docstring); `run.py --config task|both` runs them for real given quota.
# --rpm 14 / --tpm 200000 keep a free-tier Gemini key under its per-minute quotas; on a paid key
# set RPM/TPM high. Datasets go one at a time (both real configs), so a quota stop leaves complete
# pairs; rerunning continues where it left off (--resume).
set -e
cd "$(dirname "$0")"
DATASETS="tickets bugs hosts configs code threads revisions logs"
N="${N:-10}"
for d in $DATASETS; do
  for config in baseline content; do
    python3 run.py --dataset "$d" --config "$config" --limit "$N" --rpm "${RPM:-14}" --tpm "${TPM:-200000}" --resume
  done
done
python3 replay.py
python3 sweep.py --datasets $DATASETS
python3 summarize.py
