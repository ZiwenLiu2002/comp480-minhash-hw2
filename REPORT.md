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

**Experiments.** The first 10 tasks of each dataset (80 tasks) were run in each configuration.
Because of the free-tier quota (500 requests/day), baseline and content-only were run with the
agent, and task-only and both were obtained by replaying the task stream through `policy.py`:
reused tasks are graded by `verify.py`, and missed tasks take the corresponding baseline/content
run. Running task-only and both live on logs and configs gave the same reuse decisions (6 reused
tasks each, all correct).

## 2. Results

**Table 1. Totals over 80 tasks.** Time excludes rate-limit waits; overhead (MinHash lookup and
content processing) is included in time.

| Config | Accuracy | Requests | Tool calls | Input tokens | Time (s) | Overhead (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 99% | 978 | 898 | 6,569,838 | 799 | 0 |
| Task reuse | 99% | 668 (−32%) | 615 (−32%) | 4,369,987 (−34%) | 587 (−27%) | 13 |
| Content reuse | 96% | 990 (+1%) | 910 (+1%) | 6,535,837 (−1%) | 850 (+6%) | 466 |
| Both | 98% | 648 (−34%) | 596 (−34%) | 4,550,352 (−31%) | 591 (−26%) | 321 |

**Table 2. Per dataset.** Accuracy and input tokens relative to baseline (full per-dataset metrics
are in `results/summary.md`).

| Dataset | Accuracy (B / T / C / Both) | Tasks reused | Tokens: Task | Tokens: Content | Tokens: Both |
|---|---|---:|---:|---:|---:|
| tickets | 90 / 90 / 90 / 90 | 0 | +0% | +98% | +86% |
| bugs | 100 / 100 / 100 / 100 | 2 | −27% | +2% | −14% |
| hosts | 100 / 100 / 100 / 100 | 4 | −39% | −11% | −52% |
| configs | 100 / 100 / 90 / 90 | 6 | −41% | +5% | −49% |
| code | 100 / 100 / 100 / 100 | 2 | −18% | −15% | −33% |
| threads | 100 / 100 / 100 / 100 | 4 | −45% | −24% | −62% |
| revisions | 100 / 100 / 90 / 100 | 3 | −26% | −0% | −32% |
| logs | 100 / 100 / 100 / 100 | 6 | −74% | −43% | −77% |

![Efficiency vs correctness](figures/efficiency_vs_correctness.png)

![Performance across datasets](figures/tokens_per_dataset.png)

![Impact of similarity threshold](figures/threshold_sweep.png)

![Overhead vs savings](figures/overhead_vs_savings.png)

## 3. Questions

**Q1. When is task reuse beneficial?**
When the same item is submitted again after it has been solved and verified. A match skips the
agent entirely: no model requests, tool calls or tokens, only a 0.17 ms lookup. The most suitable
tasks are those whose answer is fully determined by a few fields, such as the corpus questions
(scenario, kind, target) and re-submitted tickets or bug reports with only cosmetic edits. In our
runs 27 of 80 tasks were reused with no errors, and logs and configs saved 74% and 41% of input
tokens. Reuse needs repeats: the first 10 tickets contain no duplicate, so tickets saved nothing.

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

τ = 0.6 is the lowest threshold in our sweep (step 0.1) with no errors. A single threshold does not fit every dataset: bugs
has no errors from τ = 0.4, and the corpus datasets have none even at τ = 0, where a higher τ only
loses paraphrased duplicates (hosts: 13 reuses at τ = 0 vs. 10 at τ = 0.6).

**Q4. When is content-level reuse effective?**
When the agent reads files that are near-copies of each other line by line. On revisions and hosts
it removed 20% and 18% of tool-output characters, since the agent read similar document versions
and host inventories one after another. It gives little benefit on logs and threads: log lines
differ in timestamps and hostnames, so the diff is as long as the file, and email threads are
different messages with little shared text. Overall it removed 6.8% of tool-output characters,
which is small compared with the instructions, history and conversation re-sent on every request,
so token differences between content and baseline (e.g. +98% on tickets) mostly reflect different
agent trajectories rather than the compression.

**Q5. Which optimization is more valuable?**
Task reuse. It kept accuracy at 99% while reducing requests and tool calls by 32%, input tokens by
34% and time by 27%. Content reuse cannot reduce tool calls, and its token and time savings were not
measurable in our runs. Its three failures (all passed in the baseline) did not depend on compression: when re-run, these
tasks passed or failed regardless of whether any output was compressed. I would prefer task reuse for workloads with repeated requests and
a clear validation key, and content reuse for workloads where each task is new but requires reading
many similar files.

**Q6. What are the limitations of MinHash for agents?**
MinHash measures word overlap, not meaning. One changed field or sentence can change the answer
while similarity stays high, and a paraphrase of the same request can have similarity around 0.2.
For docs and citations, equivalence depends on external content, so text similarity is not a safe
signal. Overhead can also outweigh savings: content processing runs on every tool output but only
pays off when similar files are read, and task lookup saves nothing on a stream without repeats.
**Improvement:** for content reuse, choose the reference as the most central file of a group of
similar files (found from the MinHash signatures) instead of the first file read. If the first file
is an outlier, its unusual lines currently appear as changes in every other file's diff.

## 4. Reproduction

Clone the course repositories next to this one (or set `ASSIGNMENT_DIR` / `SPARTACUS_DIR`) and put
the Gemini key in `~/.config/spartacus/env`. MinHash uses the fixed seed 580.

```bash
git clone https://github.com/sahiljoshi515/Assignment2_COMP_580
```
```bash
git clone https://github.com/sahiljoshi515/Spartacus
```
Run all experiments and generate the tables and figures:
```bash
./run_all.sh
```
Run one configuration live:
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
