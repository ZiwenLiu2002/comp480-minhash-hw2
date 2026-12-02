"""Offline threshold sweep for task-level reuse (no model calls).

    python3 sweep.py --datasets tickets bugs hosts --thresholds 0 0.3 0.5 0.6 0.7 0.8 0.9 1.0

Replays each dataset's incoming stream against history.jsonl only (no agent answers
are added, since there is no agent here), and grades every reused answer with the
dataset's verify.py. Reports, per threshold: reuse rate, reuse precision, and wrong
reuses. Also runs a "text only" ablation that drops the validation-key gate.
"""

import argparse
import json
import os

import policy
import run

DEFAULT_THRESHOLDS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def text_only(index, task):
    """Ablation: best MinHash neighbour above threshold, ignoring the key gate."""
    sig = policy.mh.minhash(index.text(task))
    hits = index.lsh.query(sig, index.threshold)
    if not hits:
        return None
    return dict(index.records[hits[0][1]][1])


def sweep(dataset, thresholds):
    grade = run.load_grader(dataset)
    tasks = run.load_tasks(dataset)
    history = run.load_history(dataset)
    rows = []
    for gate in ("key+minhash", "minhash only"):
        for t in thresholds:
            index = policy.TaskIndex(dataset, history, threshold=t)
            reused = wrong = 0
            for task in tasks:
                answer = index.lookup(task)[0] if gate == "key+minhash" else text_only(index, task)
                if answer is None:
                    continue
                reused += 1
                checks = grade(task["tid"], answer)
                wrong += not all(ok for ok, _ in checks.values())
            rows.append({"dataset": dataset, "gate": gate, "threshold": t, "tasks": len(tasks),
                         "reused": reused, "wrong": wrong,
                         "precision": (reused - wrong) / reused if reused else None})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--thresholds", nargs="+", type=float, default=DEFAULT_THRESHOLDS)
    parser.add_argument("--out", default=os.path.join(run.HERE, "results", "sweep.jsonl"))
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as handle:
        for dataset in args.datasets:
            for row in sweep(dataset, args.thresholds):
                handle.write(json.dumps(row) + "\n")
                print("%-9s %-13s t=%.2f reused %3d/%d wrong %d" % (
                    row["dataset"], row["gate"], row["threshold"], row["reused"], row["tasks"], row["wrong"]))


if __name__ == "__main__":
    main()
