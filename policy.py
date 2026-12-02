"""Task-level reuse: answer an incoming task from a verified record, or decline.

A reuse decision has two gates, and both must pass:

1. Validation key (necessary). Each dataset's INSTRUCTIONS.md names the fields that
   must agree for two records to be the same item: product/error_code/platform for
   tickets, exception/frame/version series for bugs, scenario/kind/target for the
   corpus datasets. A record with another key is a different item, however similar
   its text. This stops hard negatives that flip a field.

2. MinHash similarity (sufficient). Where the key leaves part of the answer in the
   free text (the "story" of a ticket or bug), the estimated Jaccard of the
   3-shingle signatures must reach the dataset's threshold. On history pairs that
   share a ticket key but have different answers, Jaccard tops out at 0.53; edited
   duplicates start at 0.65, so 0.60 sits in the gap. Paraphrased duplicates
   (~0.2-0.35) are left to the agent on purpose: matching them would also match the
   hard negatives. Where the key fully identifies the request (corpus datasets), the
   threshold is 0 and the key decides.

Candidates come from the LSH index plus the record's key block (so a key-complete
dataset still finds paraphrases LSH would miss). If two accepted candidates disagree
on the answer, the policy declines. Datasets with no rule here are never reused.
"""

import re

import minhash as mh

MARGIN = 0.10   # ~2.3 standard deviations of the 128-permutation estimate at J = 0.5


def _norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _frame(value):
    """`lattice/net/http.py::fetch:88` and `lattice.net.http.fetch` are one frame."""
    text = re.sub(r":\d+$", "", str(value).strip())
    text = text.replace(".py", "").replace("::", ".").replace("/", ".")
    return _norm(text)


def _series(value):
    """`v3.1.4` and `3.1.0` are series 3.1."""
    match = re.search(r"(\d+)\.(\d+)", str(value))
    return match.group(0) if match else _norm(value)


def _corpus_key(r):
    return (_norm(r["scenario"]), _norm(r["kind"]), _norm(r.get("target")))


def _corpus_text(r):
    return "%s %s" % (r["subject"], r["body"])


# dataset -> (validation key, text for MinHash, answer stored on a history record, threshold)
RULES = {
    "tickets": (lambda r: (_norm(r["product"]), _norm(r["error_code"]), _norm(r["platform"])),
                lambda r: "%s %s" % (r["subject"], r["body"]),
                lambda r: {"resolution_id": r["resolution_id"]},
                0.60),
    "bugs": (lambda r: (_norm(r["exception"]), _frame(r["top_frame"]), _series(r["version"])),
             lambda r: "%s %s %s" % (r["title"], r["body"], r["stacktrace"]),
             lambda r: {"component": r["component"], "root_cause": r["root_cause"]},
             0.60),
}
for _name in ("hosts", "configs", "code", "threads", "revisions", "logs"):
    RULES[_name] = (_corpus_key, _corpus_text, lambda r: r["answer"], 0.0)


class TaskIndex:
    """Verified records of one dataset, searchable by MinHash and gated by key."""

    def __init__(self, dataset, history, threshold=None):
        self.rule = RULES.get(dataset)
        self.lsh = mh.LSHIndex(bands=32, rows=4)
        self.records = {}   # id -> (key, answer)
        self.shingles = {}  # id -> shingle set, for the exact confirmation
        self.by_key = {}    # key -> [id]
        if self.rule is None:
            return
        self.key, self.text, history_answer, default = self.rule
        self.threshold = default if threshold is None else threshold
        for record in history:
            self._insert(record["hid"], record, history_answer(record))

    def _insert(self, rid, record, answer):
        key = self.key(record)
        self.records[rid] = (key, answer)
        self.by_key.setdefault(key, []).append(rid)
        self.shingles[rid] = mh.shingles(self.text(record))
        self.lsh.add(rid, mh.signature(self.shingles[rid]))

    def add(self, task, answer):
        """Index an answer the verifier accepted, so later duplicates can reuse it."""
        if self.rule is not None and answer is not None:
            self._insert(task["tid"], task, answer)

    def lookup(self, task):
        """(answer, info) for a safe reuse, or (None, info) to run the agent."""
        if self.rule is None:
            return None, {"reason": "no reuse rule for this dataset"}
        key = self.key(task)
        task_shingles = mh.shingles(self.text(task))
        sig = mh.signature(task_shingles)
        pool = self.lsh.candidates(sig) | set(self.by_key.get(key, ()))
        scored = sorted(((mh.similarity(sig, self.lsh.signatures[rid]), rid) for rid in pool),
                        reverse=True)
        best = scored[0] if scored else (0.0, None)
        info = {"best_sim": round(best[0], 3), "best_id": best[1], "candidates": len(pool)}
        same_key = [(s, rid) for s, rid in scored if self.records[rid][0] == key]
        screened = [(s, rid) for s, rid in same_key if s >= self.threshold - MARGIN]
        accepted = [(mh.jaccard(task_shingles, self.shingles[rid]), rid) for _, rid in screened]
        accepted = sorted(((j, rid) for j, rid in accepted if j >= self.threshold), reverse=True)
        info["key_matches"] = len(same_key)
        if not accepted:
            info["reason"] = "no same-key candidate" if not same_key else "below threshold"
            return None, info
        answers = {repr(sorted(self.records[rid][1].items())) for _, rid in accepted}
        if len(answers) > 1:
            info["reason"] = "accepted candidates disagree"
            return None, info
        exact, rid = accepted[0]
        info.update(reason="reuse", exact_jaccard=round(exact, 3), source=rid,
                    sim=round(mh.similarity(sig, self.lsh.signatures[rid]), 3))
        return dict(self.records[rid][1]), info
