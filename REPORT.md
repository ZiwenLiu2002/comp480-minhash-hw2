# COMP 480/580 — Assignment 2: MinHash for Efficient Agent Trajectories

**Name:** Ziwen Liu  
**Repository:** https://github.com/ZiwenLiu2002/comp480-minhash-hw2  
**Model:** `gemini-3.5-flash-lite` (same prompt and harness settings in all runs)  
**Datasets (8):** tickets, bugs, hosts, configs, code, threads, revisions, logs

## 1. Methodology

**MinHash and LSH (`minhash.py`).** Text is lowercased, tokenized into words, and turned into
3-word shingles. Each shingle is hashed with `blake2b` to a 31-bit integer x, then mapped by 128
hash functions h_i(x) = (a_i·x + b_i) mod (2^31 − 1) with a_i, b_i drawn from a fixed seed (580).
The signature keeps the minimum of each h_i, and the Jaccard estimate is the fraction of matching
positions. LSH uses 32 bands × 4 rows.

**Task-level reuse (`policy.py`).** An incoming task reuses a stored answer only if:

1. its validation key equals the candidate's key — the fields each dataset's `INSTRUCTIONS.md`
   defines as "the same item" (tickets: product, error code, platform; bugs: exception, top frame,
   version series; corpus datasets: scenario, kind, target);
2. its MinHash estimate is ≥ τ − 0.10 (screen);
3. its exact Jaccard is ≥ τ (confirmation).

If accepted candidates disagree, the agent runs instead. The index starts from `history.jsonl`, and
an agent answer is added only after `verify.py` passes it. τ = 0.6 for tickets and bugs and τ = 0
for the corpus datasets, where the key alone identifies the question.

**Content-level reuse (`content.py`).** The agent's `read_file`, `grep` and `bash` tools are
wrapped. Every output shown in full is indexed. For a new output of ≥ 600 characters, LSH finds up
to 3 similar earlier outputs (estimate ≥ 0.5), and the output is replaced by an exact line diff
against the closest one:

```
[reuse] read_file inventory/web-03.txt: identical to read_file inventory/web-01.txt except
these lines (numbers are this output's; 96 lines in total):
~ 12: kernel = 5.15.0-105-generic
+ 40: /mnt/backup ...
```

Changed lines appear verbatim, so numbers, identifiers and settings are preserved. The original
output is returned if no similar output exists or the diff saves less than 30%.

**Experiments.** All four configurations were run on the first 10 incoming tasks of each dataset
(80 tasks). `run.py` builds a fresh work directory per task, applies task reuse and/or content
reuse according to the configuration, runs the agent when needed, and grades the answer with
`verify.py`. The threshold study (Q3) runs offline over all 370 incoming tasks of the 8 datasets.

## 2. Results

**Table 1. Totals over 80 tasks.** Overhead (MinHash lookup and content processing) is included in
time.

| Config | Accuracy | Requests | Tool calls | Input tokens | Time (s) | Time / request (s) | Overhead (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 99% | 978 | 898 | 6,569,838 | 799 | 0.82 | 0 |
| Task reuse | 98% | 627 (−36%) | 575 (−36%) | 4,481,982 (−32%) | 1068 | 1.70 | 25 |
| Content reuse | 96% | 990 (+1%) | 910 (+1%) | 6,535,837 (−1%) | 850 | 0.86 | 466 |
| Both | 94% | 664 (−32%) | 612 (−32%) | 4,836,195 (−26%) | 1249 | 1.88 | 355 |

The task-reuse and both configurations were run while the Gemini API was responding more slowly:
each model request took about twice as long (1.7–1.9 s vs. 0.8–0.9 s), so their total time is not
directly comparable with the other two. A fairer time comparison is the agent time removed by
reuse: the 28 reused tasks took 219 s in the baseline, against 25 ms of lookup time for all 80 tasks.

**Table 2. Per dataset.** Accuracy and input tokens relative to baseline (full metrics for every
dataset are in `results/summary.md`).

| Dataset | Accuracy (B / T / C / Both) | Reused (T / Both) | Tokens: Task | Tokens: Content | Tokens: Both |
|---|---|---:|---:|---:|---:|
| tickets | 90 / 100 / 90 / 100 | 1 / 1 | +11% | +98% | −21% |
| bugs | 100 / 90 / 100 / 90 | 2 / 2 | −5% | +2% | +42% |
| hosts | 100 / 100 / 100 / 100 | 4 / 4 | −40% | −11% | −55% |
| configs | 100 / 90 / 90 / 100 | 6 / 6 | −75% | +5% | −47% |
| code | 100 / 100 / 100 / 100 | 2 / 2 | −4% | −15% | −6% |
| threads | 100 / 100 / 100 / 100 | 4 / 4 | −43% | −24% | −60% |
| revisions | 100 / 100 / 90 / 60 | 3 / 2 | −34% | −0% | −32% |
| logs | 100 / 100 / 100 / 100 | 6 / 6 | −71% | −43% | −61% |

All reused answers passed `verify.py`; every failure in the table comes from a task the agent ran.

![Efficiency vs correctness](figures/efficiency_vs_correctness.png)

![Performance across datasets](figures/tokens_per_dataset.png)

![Impact of similarity threshold](figures/threshold_sweep.png)

![Overhead vs savings](figures/overhead_vs_savings.png)

## 3. Questions

**Q1. When is task reuse beneficial?**
When the same item is submitted again after it has been solved and verified. A match skips the
agent entirely: no model requests, tool calls or tokens, only a 0.3 ms lookup. The most suitable
tasks are those whose answer is fully determined by a few fields, such as the corpus questions
(scenario, kind, target) and re-submitted tickets or bug reports with only cosmetic edits. In our
runs 28 of 80 tasks were reused with no wrong answers, which removed 36% of requests and tool calls
and 32% of input tokens; logs and configs saved 71% and 75% of input tokens. Reuse needs repeats:
the first 10 tickets have only one, which matched an answer verified earlier in the same stream.

**Q2. Is high similarity sufficient for safe reuse?**
No. Ticket `T-c24ed9` and history record `H-fc4cec` have the same product, error code, platform,
subject and wording, but different causes ("IT forced a password reset" vs. "the battery was
swapped") and different resolutions. Their MinHash estimate is 0.61, above τ = 0.6, but their exact
Jaccard is 0.495. Our policy rejects it at the exact-Jaccard step. The key check handles the other
kind of hard negative, where one field differs: without it, MinHash alone at τ = 0.6 makes 4 wrong
reuses on tickets, 7 on bugs and 56 on the corpus datasets.

**Q3. How does the similarity threshold affect performance?**
A lower τ finds more duplicates but also accepts more hard negatives. On all 70 tickets (offline,
with the key check):

| τ | 0.8 | 0.6 | 0.5 | 0.4 | 0 |
|---|---:|---:|---:|---:|---:|
| Reused | 8 | 13 | 20 | 20 | 26 |
| Wrong | 0 | 0 | 7 | 8 | 18 |

τ = 0.6 is the lowest threshold in our sweep (step 0.1) with no errors. A single threshold does not
fit every dataset: bugs has no errors from τ = 0.4, and the corpus datasets have none even at τ = 0,
where a higher τ only loses paraphrased duplicates (hosts: 13 reuses at τ = 0 vs. 10 at τ = 0.6).

**Q4. When is content-level reuse effective?**
When the agent reads files that are near-copies of each other one at a time. On hosts, folding
removed 18% of the tool-output characters (host inventories differ in a few lines) and the
content-only run used 11% fewer input tokens than the baseline. Reading every scenario file once
through `content.py` saves 52% of characters on hosts, 59% on configs, 66% on code and 51% on
revisions. The same approach gives little benefit when outputs differ on almost every line, such as
log files with per-line timestamps (0% saved), or when the agent reads all files in one command, so
there is no second similar output to fold (configs and code folded 3 of 81 and 0 of 73 outputs
live). The saving is also small relative to the instructions, history and conversation re-sent on
every request, so a single run's token change is often dominated by the length of the agent's
trajectory (e.g. +98% on tickets).

**Q5. Which optimization is more valuable?**
Task reuse. It made no wrong reuse and reduced requests and tool calls by 36% and input tokens by
32%; its accuracy (98% vs. 99%) differs only by agent runs on tasks that were not reused. Content
reuse cannot reduce tool calls, its token saving over the 80 tasks was about 1%, and it lowered
accuracy on revisions: with both mechanisms, 4 of the 8 revisions tasks the agent ran failed, each
after 5–7 of its tool outputs were folded into diffs, while revisions scored 100% without content reuse. I would
prefer task reuse for workloads with repeated requests and a clear validation key, and use content
reuse only for workloads where each task is new, many similar files are read one by one, and the
answer does not depend on telling those files apart.

**Q6. What are the limitations of MinHash for agents?**
MinHash measures word overlap, not meaning. One changed field or sentence can change the answer
while similarity stays high, and a paraphrase of the same request can have similarity around 0.2.
For docs and citations, equivalence depends on external content, so text similarity is not a safe
signal. For content reuse, a lossless diff is not the same as an equally usable input: on
revisions, where the question is which version introduced a change, showing versions as diffs of
one another led the agent to wrong answers. Overhead can also outweigh savings: content processing
runs on every tool output but only pays off when similar files are read, and task lookup saves
nothing on a stream without repeats.
**Improvement:** decide per dataset whether to enable content reuse, the same way τ is chosen per
dataset — run the agent with and without folding on tasks from the verified history, and keep
folding only where it does not lower accuracy.

## 4. Reproduction

Clone the course repositories next to this one (or set `ASSIGNMENT_DIR` / `SPARTACUS_DIR`) and put
the Gemini key in `~/.config/spartacus/env`. MinHash uses the fixed seed 580.

```bash
git clone https://github.com/sahiljoshi515/Assignment2_COMP_580
```
```bash
git clone https://github.com/sahiljoshi515/Spartacus
```
Run all experiments (4 configurations × 8 datasets) and generate the tables and figures:
```bash
./run_all.sh
```
Run one configuration:
```bash
python3 run.py --dataset logs --config both --limit 10 --rpm 14 --resume
```
Threshold sweep and content-reuse test (no model calls):
```bash
python3 sweep.py --datasets tickets bugs hosts configs code threads revisions logs
```
```bash
python3 tests/test_content.py
```
