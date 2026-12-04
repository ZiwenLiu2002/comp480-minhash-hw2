"""Tables and figures for the report, from results/ (no model calls).

    python3 summarize.py

Writes results/summary.csv, results/summary.md and figures/*.png. Configs that have
not been run yet are skipped, so this works on partial results.
"""

import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "tests"))
RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")
DATASETS = ["tickets", "bugs", "hosts", "configs", "code", "threads", "revisions", "logs"]
CONFIGS = ["baseline", "task", "content", "both"]
LABELS = {"baseline": "Baseline", "task": "Task reuse", "content": "Content reuse", "both": "Both"}
COLORS = {"baseline": "#2a78d6", "task": "#eb6834", "content": "#1baf7a", "both": "#eda100"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5e0"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})


MAIN_N = 10            # main comparison: the first 10 tasks of every dataset


def load(dataset, config, limit=None):
    path = os.path.join(RESULTS, dataset, "%s.jsonl" % config)
    if not os.path.exists(path):
        return []
    rows = sorted((json.loads(line) for line in open(path) if line.strip()), key=lambda r: r["seq"])
    return rows[:limit]


def aggregate(rows):
    n = len(rows)
    return {"tasks": n,
            "accuracy": sum(r["passed"] for r in rows) / n,
            "reused": sum(r["reused"] for r in rows),
            "requests": sum(r["requests"] for r in rows),
            "tool_calls": sum(r["tool_calls"] for r in rows),
            "input_tokens": sum(r["input_tokens"] for r in rows),
            "wall_s": sum(r["wall_s"] for r in rows),
            "overhead_s": sum(r["lookup_s"] + r["content_s"] for r in rows),
            "folded": sum(r.get("content", {}).get("folded", 0) for r in rows),
            "tool_outputs": sum(r.get("content", {}).get("calls", 0) for r in rows)}


def table(limit, need=None):
    """{(dataset, config): aggregate} over the first `limit` tasks, only for complete runs
    (same task count as baseline, and `need` tasks if given)."""
    out = {}
    for d in DATASETS:
        base = load(d, "baseline", limit)
        for c in CONFIGS:
            rows = load(d, c, limit)
            if rows and len(rows) == len(base) and (need is None or len(rows) == need):
                out[d, c] = aggregate(rows)
    return out


def write_tables(agg, name="summary"):
    keys = ["tasks", "accuracy", "reused", "requests", "tool_calls", "input_tokens", "wall_s",
            "overhead_s", "folded", "tool_outputs"]
    with open(os.path.join(RESULTS, name + ".csv"), "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "config"] + keys)
        for (d, c), a in sorted(agg.items(), key=lambda x: (DATASETS.index(x[0][0]), CONFIGS.index(x[0][1]))):
            writer.writerow([d, c] + [round(a[k], 4) if isinstance(a[k], float) else a[k] for k in keys])
    lines = ["| Dataset | Config | Acc. | Reused | Requests | Tool calls | Input tokens | Time (s) | Overhead (ms) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    totals = {c: [] for c in CONFIGS}
    for d in DATASETS:
        for c in CONFIGS:
            if (d, c) not in agg:
                continue
            a = agg[d, c]
            totals[c].append(a)
            lines.append("| %s | %s | %.0f%% | %d | %d | %d | %s | %.0f | %.1f |" % (
                d, LABELS[c], 100 * a["accuracy"], a["reused"], a["requests"], a["tool_calls"],
                format(a["input_tokens"], ","), a["wall_s"], 1e3 * a["overhead_s"]))
    for c in CONFIGS:
        rows = totals[c]
        if not rows:
            continue
        n = sum(a["tasks"] for a in rows)
        lines.append("| **all** | **%s** | **%.0f%%** | %d | %d | %d | %s | %.0f | %.1f |" % (
            LABELS[c], 100 * sum(a["accuracy"] * a["tasks"] for a in rows) / n,
            sum(a["reused"] for a in rows), sum(a["requests"] for a in rows),
            sum(a["tool_calls"] for a in rows), format(sum(a["input_tokens"] for a in rows), ","),
            sum(a["wall_s"] for a in rows), 1e3 * sum(a["overhead_s"] for a in rows)))
    with open(os.path.join(RESULTS, name + ".md"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def fig_efficiency_vs_correctness(agg):
    """Each point is one dataset x config: input tokens relative to baseline vs accuracy."""
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    for c in CONFIGS:
        pts = [(agg[d, c]["input_tokens"] / agg[d, "baseline"]["input_tokens"], agg[d, c]["accuracy"])
               for d in DATASETS if (d, c) in agg and (d, "baseline") in agg]
        if pts:
            ax.scatter(*zip(*pts), s=42, color=COLORS[c], edgecolor="white", linewidth=1.5,
                       label=LABELS[c], zorder=3)
    ax.set_xlabel("Input tokens relative to baseline (lower is cheaper)")
    ax.set_ylabel("Task accuracy (verified)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, fontsize=8)
    ax.set_title("Efficiency vs. correctness, one point per dataset", loc="left", color=INK)
    save(fig, "efficiency_vs_correctness")


def fig_threshold():
    path = os.path.join(RESULTS, "sweep.jsonl")
    if not os.path.exists(path):
        return
    rows = [json.loads(line) for line in open(path)]
    shown = ["tickets", "bugs", "hosts"]
    fig, axes = plt.subplots(1, len(shown), figsize=(9, 3.0), sharey=True)
    for ax, d in zip(axes, shown):
        for gate, style in (("key+minhash", "-"), ("minhash only", "--")):
            pts = sorted((r["threshold"], r["reused"] - r["wrong"], r["wrong"]) for r in rows
                         if r["dataset"] == d and r["gate"] == gate)
            if not pts:
                continue
            t, good, bad = zip(*pts)
            ax.plot(t, good, style, color=COLORS["baseline"], lw=2, marker="o", ms=4,
                    label="correct reuses (%s)" % gate)
            ax.plot(t, bad, style, color=COLORS["task"], lw=2, marker="o", ms=4,
                    label="wrong reuses (%s)" % gate)
        ax.axvline(0.6 if d in ("tickets", "bugs") else 0.0, color=MUTED, lw=1, ls=":")
        ax.set_title(d, loc="left", color=INK)
        ax.set_xlabel("Similarity threshold")
    axes[0].set_ylabel("Incoming tasks (all, offline)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.25)
    fig.suptitle("Impact of the similarity threshold (dotted line: chosen threshold)", x=0.01,
                 ha="left", color=INK)
    save(fig, "threshold_sweep")


def fig_per_dataset(agg):
    """Input tokens per config, relative to that dataset's baseline."""
    fig, ax = plt.subplots(figsize=(8, 3.2))
    width = 0.2
    for i, c in enumerate(CONFIGS):
        xs, ys = [], []
        for k, d in enumerate(DATASETS):
            if (d, c) in agg and (d, "baseline") in agg:
                xs.append(k + (i - 1.5) * width)
                ys.append(agg[d, c]["input_tokens"] / agg[d, "baseline"]["input_tokens"])
        if xs:
            ax.bar(xs, ys, width * 0.9, color=COLORS[c], label=LABELS[c])
    ax.set_xticks(range(len(DATASETS)), DATASETS)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("Input tokens vs. baseline")
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, 1.13))
    save(fig, "tokens_per_dataset")


def fig_overhead(agg):
    """MinHash time (lookup + content processing, Both) vs. agent time saved by task reuse.

    The saving is the baseline wall time of the tasks that were reused, which is exact: on a
    miss the task config runs the same agent path as baseline.
    """
    fig, ax = plt.subplots(figsize=(8, 3.0))
    names, overhead, saved = [], [], []
    for d in DATASETS:
        if (d, "both") not in agg:
            continue
        base = {r["tid"]: r for r in load(d, "baseline", MAIN_N)}
        names.append(d)
        overhead.append(agg[d, "both"]["overhead_s"])
        saved.append(sum(base[r["tid"]]["wall_s"] for r in load(d, "task", MAIN_N) if r["reused"]))
    if not names:
        plt.close(fig)
        return
    x = range(len(names))
    ax.bar([i - 0.2 for i in x], overhead, 0.38, color=COLORS["task"], label="MinHash time (lookup + content, Both)")
    ax.bar([i + 0.2 for i in x], [s or float("nan") for s in saved], 0.38, color=COLORS["baseline"],
           label="Agent time saved by task reuse")
    for i, s in enumerate(saved):
        if not s:
            ax.annotate("no reuse", (i + 0.2, overhead[i]), ha="center", va="bottom", fontsize=7,
                        color=MUTED, xytext=(0, 3), textcoords="offset points")
    ax.set_yscale("log")
    ax.set_xticks(list(x), names)
    ax.set_ylabel("Seconds (log scale)")
    ax.legend(ncol=2, loc="upper left", bbox_to_anchor=(0, 1.15))
    save(fig, "overhead_vs_savings")


def save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, name + ".png"), dpi=200)
    plt.close(fig)


def main():
    agg = table(MAIN_N)
    write_tables(agg)
    fig_efficiency_vs_correctness(agg)
    fig_threshold()
    fig_per_dataset(agg)
    fig_overhead(agg)


if __name__ == "__main__":
    main()
