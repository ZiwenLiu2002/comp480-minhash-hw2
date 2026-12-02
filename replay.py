"""Derive the `task` and `both` configs from real `baseline` and `content` runs (no model calls).

    python3 replay.py                      # every dataset that has the real runs
    python3 replay.py --dataset tickets

Why this is exact rather than a simulation: with task-level reuse on, each incoming
task is either answered from the index (no agent, no model call) or handed to the
agent unchanged. A missed task therefore runs exactly the code path of the config
without task reuse: `task` misses are `baseline` runs, `both` misses are `content`
runs. So the stream is replayed in `seq` order with the real TaskIndex:

  * hit   -> the reused answer is graded by the dataset's verify.py; cost = lookup time.
  * miss  -> the recorded run of the same task in the paired config is taken as is
             (requests, tool calls, tokens, time, pass/fail), plus the lookup time.
             If it passed, its answer.json enters the index, as in run.py.

The only thing given up is re-sampling the agent on missed tasks, which would add
run-to-run noise but no information about reuse. A free-tier daily quota of 500
model requests is why the two reuse configs are derived this way; run.py runs them
for real (`--config task|both`) given more quota.
"""

import argparse
import json
import os
import time

import policy
import run

PAIRED = {"task": "baseline", "both": "content"}
DATASETS = ["tickets", "bugs", "hosts", "configs", "code", "threads", "revisions", "logs"]


def replay(dataset, config, results):
    source = os.path.join(results, dataset, "%s.jsonl" % PAIRED[config])
    if not os.path.exists(source):
        return None
    recorded = {r["tid"]: r for r in map(json.loads, open(source))}
    tasks = [t for t in run.load_tasks(dataset) if t["tid"] in recorded]
    if len(tasks) != len(recorded):
        raise SystemExit("%s: recorded tasks are not a prefix of the stream" % source)
    grade = run.load_grader(dataset)
    index = policy.TaskIndex(dataset, run.load_history(dataset))
    rows = []
    for task in tasks:
        t0 = time.perf_counter()
        hit, match = index.lookup(task)
        lookup_s = time.perf_counter() - t0
        if hit is not None:
            checks = grade(task["tid"], hit)
            row = {"tid": task["tid"], "seq": task["seq"], "requests": 0, "tool_calls": 0,
                   "input_tokens": 0, "output_tokens": 0, "reused": True,
                   "lookup_s": lookup_s, "content_s": 0.0, "match": match,
                   "passed": all(ok for ok, _ in checks.values()),
                   "failed_checks": [k for k, (ok, _) in checks.items() if not ok],
                   "throttle_s": 0.0, "wall_s": lookup_s}
        else:
            row = dict(recorded[task["tid"]], match=match, lookup_s=lookup_s)
            row["wall_s"] = recorded[task["tid"]]["wall_s"] + lookup_s
            if row["passed"]:
                workdir = os.path.join(results, "work", dataset, PAIRED[config], task["tid"])
                index.add(task, run.read_answer(workdir))
        row["replayed_from"] = PAIRED[config]
        rows.append(row)
    with open(os.path.join(results, dataset, "%s.jsonl" % config), "w") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", action="append", help="default: all eight")
    parser.add_argument("--out", default=os.path.join(run.HERE, "results"))
    args = parser.parse_args()
    for dataset in args.dataset or DATASETS:
        for config in PAIRED:
            rows = replay(dataset, config, args.out)
            if rows is None:
                continue
            reused = [r for r in rows if r["reused"]]
            print("%-9s %-4s tasks=%2d reused=%2d (wrong %d) accuracy=%.0f%% requests=%d" % (
                dataset, config, len(rows), len(reused), sum(not r["passed"] for r in reused),
                100 * sum(r["passed"] for r in rows) / len(rows), sum(r["requests"] for r in rows)))


if __name__ == "__main__":
    main()
