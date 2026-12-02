"""Run the Spartacus agent over one dataset's incoming stream and record metrics.

    python3 run.py --dataset tickets --config baseline
    python3 run.py --dataset hosts --config both --limit 10

Configs: baseline | task (task-level reuse) | content (content-level reuse) | both.
Tasks are processed in `seq` order, one at a time, so a task can reuse the
verified answer of an earlier incoming task. One JSON line per task is appended
to results/<dataset>/<config>.jsonl.
"""

import argparse
import importlib.util
import json
import os
import re
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ASSIGNMENT = os.environ.get("ASSIGNMENT_DIR", os.path.join(ROOT, "Assignment2_COMP_580"))
SPARTACUS = os.environ.get("SPARTACUS_DIR", os.path.join(ROOT, "Spartacus"))
sys.path[:0] = [SPARTACUS, ASSIGNMENT, HERE]

from spartacus import Harness, loop, provider, tools  # noqa: E402

MODEL = "gemini-3.5-flash-lite"
PROMPT = ("Solve the request in task.json by following INSTRUCTIONS.md in this directory. "
          "Write the final answer to answer.json exactly as INSTRUCTIONS.md specifies.")
WRAPPED_TOOLS = ("read_file", "grep", "bash")


def dataset_dir(name):
    return os.path.join(ASSIGNMENT, "assignment2", "datasets", name)


def load_tasks(name):
    folder = os.path.join(dataset_dir(name), "env", "incoming")
    tasks = [json.load(open(os.path.join(folder, f))) for f in os.listdir(folder)]
    return sorted(tasks, key=lambda t: t["seq"])


def load_history(name):
    with open(os.path.join(dataset_dir(name), "env", "history.jsonl")) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_grader(name):
    """The dataset's own verify.py, imported unchanged; we only call its grade()."""
    path = os.path.join(dataset_dir(name), "verify.py")
    spec = importlib.util.spec_from_file_location("verify_%s" % name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.grade


def _key(text):
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def build_workdir(name, task, workdir):
    """INSTRUCTIONS.md, history.jsonl, db.json (if any), task.json, plus the task's scenario files."""
    env = os.path.join(dataset_dir(name), "env")
    shutil.rmtree(workdir, ignore_errors=True)
    os.makedirs(workdir)
    for fname in ("INSTRUCTIONS.md", "history.jsonl", "db.json"):
        if os.path.exists(os.path.join(env, fname)):
            shutil.copy(os.path.join(env, fname), workdir)
    scenarios = os.path.join(env, "scenarios")
    if task.get("scenario") and os.path.isdir(scenarios):
        match = [d for d in os.listdir(scenarios) if _key(d) == _key(task["scenario"])]
        if match:
            shutil.copytree(os.path.join(scenarios, match[0]), workdir, dirs_exist_ok=True)
    with open(os.path.join(workdir, "task.json"), "w") as handle:
        json.dump(task, handle, indent=2)


def wrap_tools(workdir, reuse):
    """Core tools whose outputs pass through the content-reuse layer before the model sees them."""
    wrapped = []
    for core in tools.core_tools(workdir):
        if core.name in WRAPPED_TOOLS:
            def run(_core=core, **args):
                return reuse.process(_core.name, args, str(_core.run(**args)))
            wrapped.append(tools.Tool(core.name, core.spec, run))
    return wrapped


def read_answer(workdir):
    try:
        with open(os.path.join(workdir, "answer.json")) as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def run_agent(workdir, reuse, stats):
    def on_event(kind, payload):
        if kind == "assistant":
            stats["requests"] += 1
            stats["input_tokens"] += payload.get("usage", {}).get("input", 0)
            stats["output_tokens"] += payload.get("usage", {}).get("output", 0)
        elif kind == "tool_start":
            stats["tool_calls"] += 1

    extra = wrap_tools(workdir, reuse) if reuse else None
    agent = Harness(workdir, model=MODEL, extra_tools=extra, on_event=on_event,
                    enable_subagents=False, persist=False, max_turns=40)
    try:
        agent.run(PROMPT)
    except Exception as error:  # a crashed run is a failed task, not a crashed experiment
        if "HTTP 429" in str(error):
            raise QuotaError(str(error)) from error  # not the agent's fault: retry the task
        stats["error"] = "%s: %s" % (type(error).__name__, error)


class QuotaError(RuntimeError):
    """The API refused for quota; the task is re-run from scratch, never scored as failed."""


def limit_rate(rpm, tpm):
    """Stay under requests-per-minute and input-tokens-per-minute quotas (free API tiers).

    Wraps the provider call the loop uses, at runtime; the harness source is untouched.
    The next request is assumed to be as large as the previous one (context only grows
    within a task). Time spent waiting here is excluded from wall_s.
    """
    gap, last, real = 60.0 / rpm, [0.0], provider.complete
    window = []  # (time, input tokens) of requests in the last minute

    def complete(*args, **kwargs):
        now = time.monotonic()
        wait = last[0] + gap - now
        window[:] = [(t, n) for t, n in window if t > now - 60]
        expected = window[-1][1] if window else 0
        if tpm and window and sum(n for _, n in window) + expected > tpm:
            wait = max(wait, window[0][0] + 60 - now)
        if wait > 0:
            time.sleep(wait)
            THROTTLE[0] += wait
        last[0] = time.monotonic()
        reply = real(*args, **kwargs)
        window.append((time.monotonic(), reply.get("usage", {}).get("input", 0)))
        return reply

    loop.provider = type("Throttled", (), {"complete": staticmethod(complete)})


THROTTLE = [0.0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", choices=["baseline", "task", "content", "both"], default="baseline")
    parser.add_argument("--limit", type=int, default=0, help="first N tasks only (0 = all)")
    parser.add_argument("--threshold", type=float, default=None, help="override the reuse threshold")
    parser.add_argument("--out", default=os.path.join(HERE, "results"))
    parser.add_argument("--rpm", type=float, default=0, help="max model requests per minute (0 = no limit)")
    parser.add_argument("--tpm", type=float, default=0, help="max input tokens per minute (0 = no limit)")
    parser.add_argument("--tids", nargs="*", help="only these task ids (no other task enters the index)")
    parser.add_argument("--resume", action="store_true", help="keep finished tasks, continue the rest")
    args = parser.parse_args(argv)
    if args.rpm or args.tpm:
        limit_rate(args.rpm or 1e9, args.tpm)

    use_task = args.config in ("task", "both")
    use_content = args.config in ("content", "both")
    grade = load_grader(args.dataset)
    tasks = load_tasks(args.dataset)[: args.limit or None]
    if args.tids:
        tasks = [t for t in tasks if t["tid"] in args.tids]

    index = None
    if use_task:
        import policy
        index = policy.TaskIndex(args.dataset, load_history(args.dataset), threshold=args.threshold)

    out_dir = os.path.join(args.out, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "%s.jsonl" % args.config)
    done = {}
    if args.resume and os.path.exists(out_path):
        done = {r["tid"]: r for r in map(json.loads, open(out_path)) if r}
    else:
        open(out_path, "w").close()

    for task in tasks:
        workdir = os.path.join(args.out, "work", args.dataset, args.config, task["tid"])
        if task["tid"] in done:  # resumed: restore what this task added to the index
            if index and done[task["tid"]]["passed"] and not done[task["tid"]]["reused"]:
                index.add(task, read_answer(workdir))
            continue
        for attempt in range(6):
            try:
                stats = run_task(args, task, workdir, index, use_content, grade)
                break
            except QuotaError as error:
                if "PerDay" in str(error) or attempt == 5:
                    sys.exit("daily quota exhausted at %s; rerun with --resume later" % task["tid"])
                quota = re.findall(r'"quota(?:Id|Metric)": "([^"]+)"', str(error))
                print("rate limited (%s); waiting 65 s" % (quota or "unknown quota"), flush=True)
                time.sleep(65)
        with open(out_path, "a") as handle:
            handle.write(json.dumps(stats) + "\n")
        print("%s %-9s %s pass=%s reused=%s req=%d tools=%d in_tok=%d %.1fs" % (
            args.dataset, args.config, task["tid"], stats["passed"], stats["reused"],
            stats["requests"], stats["tool_calls"], stats["input_tokens"], stats["wall_s"]),
            flush=True)


def run_task(args, task, workdir, index, use_content, grade):
    """One task end to end: lookup, agent if needed, verification, indexing."""
    build_workdir(args.dataset, task, workdir)
    stats = {"tid": task["tid"], "seq": task["seq"], "requests": 0, "tool_calls": 0,
             "input_tokens": 0, "output_tokens": 0, "reused": False,
             "lookup_s": 0.0, "content_s": 0.0}
    start, THROTTLE[0] = time.perf_counter(), 0.0

    hit = None
    if index:
        t0 = time.perf_counter()
        hit, stats["match"] = index.lookup(task)
        stats["lookup_s"] = time.perf_counter() - t0
    if hit is not None:
        stats["reused"] = True
        with open(os.path.join(workdir, "answer.json"), "w") as handle:
            json.dump(hit, handle)
    else:
        reuse = None
        if use_content:
            import content
            reuse = content.ContentReuse()
        run_agent(workdir, reuse, stats)
        if reuse:
            stats["content_s"] = reuse.seconds
            stats["content"] = reuse.summary()
            with open(os.path.join(workdir, "reuse_log.json"), "w") as handle:
                json.dump(reuse.log, handle, indent=1)  # for inspecting what the model was shown

    answer = read_answer(workdir)
    checks = grade(task["tid"], answer)
    stats["passed"] = all(ok for ok, _ in checks.values())
    stats["failed_checks"] = [k for k, (ok, _) in checks.items() if not ok]
    stats["throttle_s"] = THROTTLE[0]
    stats["wall_s"] = time.perf_counter() - start - THROTTLE[0]
    # Only an answer the verifier accepted enters the index (never a reused one twice).
    if index and stats["passed"] and not stats["reused"]:
        index.add(task, answer)
    return stats


if __name__ == "__main__":
    main()
