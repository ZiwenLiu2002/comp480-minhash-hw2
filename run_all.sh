#!/bin/sh
# Every experiment in the report: 4 configurations on the first 10 incoming tasks of 8 datasets,
# then the threshold sweep, tables and figures. --rpm/--tpm keep a free-tier Gemini key under its
# per-minute quotas; --resume continues an interrupted run.
set -e
cd "$(dirname "$0")"
DATASETS="tickets bugs hosts configs code threads revisions logs"
for d in $DATASETS; do
  for config in baseline task content both; do
    python3 run.py --dataset "$d" --config "$config" --limit 10 --rpm "${RPM:-14}" --tpm "${TPM:-200000}" --resume
  done
done
python3 sweep.py --datasets $DATASETS
python3 summarize.py
