# MinHash Reuse for the Spartacus Agent — COMP 480/580 Assignment 2

Model: `gemini-3.5-flash-lite` in every run, with the same prompt, harness settings and task order
in all four configurations. The harness, datasets and verifiers are unchanged; every pass/fail
comes from the dataset's own `verify.py`.

**Datasets (8 of 10):** tickets, bugs, hosts, configs, code, threads, revisions, logs.

## 1. Methodology

### `minhash.py` — MinHash and LSH
* **Shingles:** text is lowercased and split into word tokens; shingles are all 3-word windows.
* **Signatures:** each shingle is hashed once with `blake2b` to 31 bits (x), then mapped by 128
  universal hash functions h_i(x) = (a_i·x + b_i) mod (2^31 − 1), with a_i, b_i drawn from a NumPy
  generator with fixed seed 580. The signature is the minimum of each h_i over the set. The
  estimated Jaccard is the fraction of equal signature positions.
* **LSH:** 32 bands × 4 rows. A pair with J ≥ 0.5 becomes a candidate with probability ≥ 0.87.

### `policy.py` — task-level reuse
An incoming task reuses a stored answer only if all three checks pass:

1. **Validation key.** The fields that `INSTRUCTIONS.md` says define "the same item" must be equal:
   (product, error_code, platform) for tickets; (exception, normalised top frame, version series)
   for bugs; (scenario, kind, target) for the corpus datasets. A candidate with a different key is
   rejected however similar its text.
2. **MinHash screen.** Estimated similarity ≥ τ − 0.10.
3. **Exact confirmation.** Exact Jaccard of the shingle sets ≥ τ. It runs only on the few
   candidates that pass the screen, and removes estimator noise at the decision point.

Candidates are the LSH bucket hits plus every indexed record with the same key. If accepted
candidates disagree on the answer, the policy declines. The index starts from `history.jsonl`
(already verified); an agent answer is added only after `verify.py` passes it. Thresholds:
τ = 0.60 for tickets and bugs; τ = 0 for the corpus datasets, where the key fully identifies the
question and the request text is only a paraphrase.

### `content.py` — content-level reuse
The layer wraps the agent's `read_file`, `grep` and `bash` tools through the harness's
`extra_tools` hook, with state for one trajectory.

* Every tool output shown to the model in full becomes a reference and is indexed with LSH.
* For a new output of ≥ 600 characters, LSH plus an estimate ≥ 0.5 pick up to 3 references.
  `difflib` computes an exact line diff against each, and the shortest is returned:
  ```
  [reuse] read_file inventory/web-03.txt: identical to read_file inventory/web-01.txt except
  these lines (numbers are this output's; 96 lines in total):
  ~ 12: kernel = 5.15.0-105-generic
  + 40: /mnt/backup ...
  - (line 57 of the reference removed) fluent-bit = active
  ```
  The output is exactly reconstructible from the reference plus the diff, so every number,
  identifier and changed setting is preserved verbatim (checked by `tests/test_content.py` on
  every scenario file of the six corpus datasets).
* The original output is returned when it is short, when no similar reference exists, or when the
  diff saves less than 30%. A folded output never becomes a reference.

### Experimental setup
`run.py` runs one dataset × config: for each task it builds a fresh work directory, looks the task
up (if task reuse is on), otherwise runs the agent, grades the answer with `verify.py`, and indexes
it if it passed. It records requests, tool calls, input tokens, wall time, and the time spent in
MinHash lookup and content processing (included in the time).

The free-tier Gemini key allows 500 requests per day (≈ 11 per task), so we ran the **first 10
incoming tasks of each dataset** (80 tasks). Baseline and content-only were run for real; task-only
and both were derived from them by `replay.py`. This is exact: with task reuse on, a task is either
answered from the index (no model call; the reused answer is graded by `verify.py`) or handed to the
agent unchanged, so a miss in `task` is a baseline run and a miss in `both` is a content run.
`replay.py` walks the stream with the real `TaskIndex`, uses the recorded paired run on a miss
(plus the lookup time), and indexes its answer if it passed. `run.py --config task|both` runs the
two configs live; we did so on two datasets to check the replay (Section 2).

## 2. Results

First 10 tasks of each dataset. Time excludes client-side rate-limit waits; overhead is MinHash
lookup plus content processing.

| Dataset | Config | Acc. | Reused | Requests | Tool calls | Input tokens | Time (s) | Overhead (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tickets | Baseline | 90% | 0 | 111 | 101 | 629,491 | 75 | 0.0 |
| tickets | Task reuse | 90% | 0 | 111 | 101 | 629,491 | 75 | 1.9 |
| tickets | Content reuse | 90% | 0 | 132 | 122 | 1,247,703 | 143 | 72.4 |
| tickets | Both | 90% | 1 | 115 | 106 | 1,170,214 | 131 | 70.6 |
| bugs | Baseline | 100% | 0 | 106 | 96 | 1,161,249 | 205 | 0.0 |
| bugs | Task reuse | 100% | 2 | 86 | 78 | 845,169 | 190 | 2.7 |
| bugs | Content reuse | 100% | 0 | 109 | 99 | 1,181,203 | 92 | 90.4 |
| bugs | Both | 100% | 2 | 90 | 82 | 995,914 | 77 | 74.2 |
| hosts | Baseline | 100% | 0 | 96 | 86 | 451,206 | 62 | 0.0 |
| hosts | Task reuse | 100% | 4 | 58 | 52 | 273,015 | 39 | 1.5 |
| hosts | Content reuse | 100% | 0 | 104 | 94 | 400,100 | 119 | 33.5 |
| hosts | Both | 100% | 4 | 61 | 55 | 215,834 | 79 | 17.6 |
| configs | Baseline | 100% | 0 | 119 | 109 | 672,399 | 84 | 0.0 |
| configs | Task reuse | 100% | 6 | 61 | 57 | 393,594 | 45 | 1.6 |
| configs | Content reuse | 90% | 0 | 118 | 108 | 704,089 | 81 | 53.5 |
| configs | Both | 90% | 6 | 54 | 50 | 342,289 | 40 | 20.4 |
| code | Baseline | 100% | 0 | 117 | 107 | 596,391 | 76 | 0.0 |
| code | Task reuse | 100% | 2 | 97 | 89 | 489,093 | 65 | 1.4 |
| code | Content reuse | 100% | 0 | 110 | 100 | 505,015 | 90 | 40.1 |
| code | Both | 100% | 2 | 87 | 79 | 399,150 | 68 | 31.8 |
| threads | Baseline | 100% | 0 | 165 | 155 | 1,138,281 | 117 | 0.0 |
| threads | Task reuse | 100% | 4 | 103 | 97 | 631,506 | 72 | 1.5 |
| threads | Content reuse | 100% | 0 | 155 | 145 | 867,658 | 110 | 49.0 |
| threads | Both | 100% | 4 | 85 | 79 | 429,509 | 63 | 25.9 |
| revisions | Baseline | 100% | 0 | 146 | 136 | 1,252,612 | 94 | 0.0 |
| revisions | Task reuse | 100% | 3 | 109 | 102 | 932,779 | 67 | 1.5 |
| revisions | Content reuse | 90% | 0 | 159 | 149 | 1,248,511 | 125 | 98.1 |
| revisions | Both | 100% | 3 | 112 | 105 | 846,968 | 89 | 67.5 |
| logs | Baseline | 100% | 0 | 118 | 108 | 668,209 | 86 | 0.0 |
| logs | Task reuse | 100% | 6 | 43 | 39 | 175,340 | 34 | 1.4 |
| logs | Content reuse | 100% | 0 | 103 | 93 | 381,558 | 89 | 29.1 |
| logs | Both | 100% | 6 | 44 | 40 | 150,474 | 45 | 12.5 |
| **all** | **Baseline** | **99%** | 0 | 978 | 898 | 6,569,838 | 799 | 0.0 |
| **all** | **Task reuse** | **99%** | 27 | 668 | 615 | 4,369,987 | 587 | 13.5 |
| **all** | **Content reuse** | **96%** | 0 | 990 | 910 | 6,535,837 | 850 | 466.1 |
| **all** | **Both** | **98%** | 28 | 648 | 596 | 4,550,352 | 591 | 320.5 |

| Relative to baseline | Accuracy | Requests | Tool calls | Input tokens | Time |
|---|---:|---:|---:|---:|---:|
| Task reuse | 99% → 99% | −31.7% | −31.5% | −33.5% | −26.5% |
| Content reuse | 99% → 96% | +1.2% | +1.3% | −0.5% | +6.4% |
| Both | 99% → 98% | −33.7% | −33.6% | −30.7% | −26.0% |

Task reuse answered 27 of 80 tasks from the index with 0 wrong reuses. Content reuse folded 62 of
689 tool outputs (6.8% of tool-output characters). Lookup costs 0.17 ms per task and content
processing 0.68 ms per tool output, against ≈ 10 s and 82 K input tokens for one baseline task.

**Live check of the replay.** We also ran `task` and `both` live with `run.py` on logs and configs
(first 10 tasks each; `results_live/`):

| Dataset | Config | Reused (replay / live) | Wrong reuses | Acc. (replay / live) | Requests (replay / live) |
|---|---|---:|---:|---:|---:|
| logs | Task reuse | 6 / 6 | 0 / 0 | 100% / 100% | 43 / 38 |
| logs | Both | 6 / 6 | 0 / 0 | 100% / 100% | 44 / 42 |
| configs | Task reuse | 6 / 6 | 0 / 0 | 100% / 90% | 61 / 48 |
| configs | Both | 6 / 6 | 0 / 0 | 90% / 100% | 54 / 50 |

The live runs reused exactly the same tasks, all correctly. The remaining differences come from
agent runs on missed tasks (the one live failure, `T-807878`, was not reused), i.e. the
run-to-run variance that the replay leaves out.

**Efficiency vs. correctness** (input tokens relative to baseline vs. verified accuracy, one point
per dataset × config):

![Efficiency vs correctness](figures/efficiency_vs_correctness.png)

**Performance across datasets** (input tokens per config, relative to baseline):

![Tokens per dataset](figures/tokens_per_dataset.png)

**Impact of the similarity threshold** (correct and wrong task reuses as τ varies, with and without
the key gate; offline over all 370 incoming tasks of the 8 datasets, no model calls):

![Threshold sweep](figures/threshold_sweep.png)

**Computational overhead vs. savings** (MinHash time vs. agent time saved by task reuse):

![Overhead vs savings](figures/overhead_vs_savings.png)

## 3. Discussion

**Q1. When is task reuse beneficial?** When the stream contains re-submissions of an item that
was already solved and verified, and the answer depends only on that item. A hit eliminates the
whole agent execution: zero requests, tool calls and tokens, for 0.17 ms of lookup. Live, 27 of 80
tasks were reused with 0 errors (−32% requests, −34% input tokens). Most suitable are:
* **corpus questions**, where the key (scenario, kind, target) fully determines the answer, so even
  a paraphrased request can be reused safely;
* **tickets and bugs that are copies with cosmetic edits** (changed greeting, signature or
  reporter, same story).

Reuse grows with stream length because every verified answer becomes reusable: offline over the
full streams, 100 of 370 tasks are reused with 0 errors. A stream without repeats gains nothing:
the first duplicate on tickets is task 11, so tickets had 0 hits in our live runs.

**Q2. Is high similarity sufficient for safe reuse?** No. Ticket `T-c24ed9` and history record
`H-fc4cec` share the key (PixelForge, E-4133, macOS), the subject, greeting, version line and
sign-off; only the cause differs ("IT forced a password reset" vs. "the battery was swapped and the
clock came back wrong"), and so does the resolution. Their exact Jaccard is 0.495, but the
128-permutation estimate is 0.609, above τ = 0.6, so an estimate-only policy would have reused the
wrong answer. Our policy passes the screen (τ − 0.10) but rejects at the exact confirmation
(0.495 < 0.60). Without the key gate it is worse: MinHash alone at τ = 0.6 makes 4 wrong reuses on
tickets, 7 on bugs and 56 on the corpus datasets, where tasks about different targets share most of
their wording. The key catches field flips; the exact Jaccard catches changed stories.

**Q3. How does the threshold affect performance?** Lowering τ finds more duplicates but admits hard
negatives. On tickets (with the key gate):

| τ | 0.8 | 0.6 | 0.5 | 0.4 | 0 |
|---|---:|---:|---:|---:|---:|
| reused | 8 | 13 | 20 | 20 | 26 |
| wrong | 0 | 0 | 7 | 8 | 18 |

Same-key ticket pairs with different answers reach J = 0.53 at most, while edited duplicates start
at 0.65; τ = 0.6 sits in that gap. A single threshold is not appropriate for every dataset: bugs is
error-free from τ = 0.4, and the corpus datasets are error-free even at τ = 0, where any τ > 0 only
discards paraphrased hits (hosts: 13 hits at τ = 0, 10 at τ = 0.6). τ should be set per dataset by
how much of the answer the key leaves undetermined.

**Q4. When is content-level reuse effective?** On datasets whose files are line-by-line near
copies. Reading every scenario file once, folding saves 52% of characters on hosts, 59% on configs,
66% on code and 51% on revisions. Live, it was most effective on revisions (20% of tool-output
characters removed) and hosts (18%), where the agent read sibling files one call at a time. It gives
little or no benefit on:
* **logs**: every line has its own timestamp and host, so the line diff is as long as the file
  (0% offline);
* **threads**: emails are separate messages on different topics, so no pair passes the 0.5 screen
  (0% offline);
* **configs and code live** (1.7% and 0%): the agent aggregated the files in one `bash` call, so
  there was no second near-identical output to fold.

Because the history file and conversation are re-sent on every request, the overall 6.8% of
tool-output characters gave no token saving measurable above run-to-run agent variance.

**Q5. Which optimization is more valuable?** Task reuse, in our runs.
* **Correctness:** task reuse made 0 wrong reuses, so accuracy is unchanged (99%). Content diffs are
  lossless; the content runs' failures (96%) did not track folding when re-run (two of them passed
  3/3 with folding, one failed 3/3 even without folding), so we attribute them to agent variance.
* **Tokens, tool calls, time:** task reuse −34% tokens, −32% tool calls, −27% time; content reuse
  no measurable saving and no tool calls saved by design.
* **Both:** −31% tokens, −34% requests, i.e. close to task reuse alone; content reuse only acts on
  the misses that task reuse cannot avoid.

Prefer task reuse for repetitive request streams with a reliable validation key. Prefer content
reuse when each task is new but the agent reads many near-identical files one at a time.

**Q6. Limitations and one improvement.**
* **Lexical similarity is not equivalence.** One flipped field or one changed sentence can change
  the answer while J stays high (hence the key gate); a paraphrase with the same meaning has
  J ≈ 0.2 and is missed. On docs and citations, equivalence depends on looked-up content, so a text
  match says nothing safe.
* **Overhead can outweigh savings.** Content processing runs on every tool output but pays off only
  on corpus-style re-reads; on code and threads it was pure overhead live (small in time). Task
  lookup on a stream with no duplicates saves nothing. A diff also asks the model to reconstruct a
  file, and the choice of reference shapes what looks unusual: in configs `T-d4fd9f` the first file
  read (canary) was the only one missing `cache.max_entries`, so that line showed as an addition in
  all eight other diffs while the real drift appeared once.
* **Improvement:** choose the content reference as the medoid of the near-duplicate group (cheap to
  find from the MinHash signatures) instead of the first file read, so an outlier is never the
  reference and its differences appear only in its own diff.

## 4. Reproducing

Requirements: Python ≥ 3.10, `numpy`, `matplotlib`. Clone the assignment and harness repositories
next to this one (or set `ASSIGNMENT_DIR` / `SPARTACUS_DIR`), and put the Gemini key in
`~/.config/spartacus/env` as the Spartacus README describes. MinHash seed is fixed (580); the
agent itself is not deterministic.

```bash
git clone https://github.com/sahiljoshi515/Assignment2_COMP_580
```
```bash
git clone https://github.com/sahiljoshi515/Spartacus
```
Offline checks (no model calls):
```bash
python3 tests/test_content.py
```
```bash
python3 sweep.py --datasets tickets bugs hosts configs code threads revisions logs
```
All experiments (baseline and content runs, replay, sweep, tables, figures):
```bash
./run_all.sh
```
Live check of the replay (task and both run for real on logs and configs):
```bash
for d in logs configs; do for c in task both; do python3 run.py --dataset $d --config $c --limit 10 --rpm 14 --out results_live --resume; done; done
```
Tables and figures from `results/`:
```bash
python3 replay.py && python3 summarize.py
```
