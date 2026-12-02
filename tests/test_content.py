"""Every folded output must rebuild, line for line, the output it replaced.

    python3 tests/test_content.py
Reads each corpus scenario's files in order through ContentReuse (as read_file
would show them) and rebuilds every folded output from its reference.
"""

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import content  # noqa: E402
import run      # noqa: E402

CORPUS = ["hosts", "configs", "code", "threads", "revisions", "logs"]
HERE_TESTS = os.path.dirname(os.path.abspath(__file__))


def apply_diff(ref_lines, folded):
    """Rebuild the new output's lines from the reference lines and a folded output."""
    body = folded.split("\n")
    total = int(re.search(r"; (\d+) lines in total", body[0]).group(1))
    removed, replaced, inserted = set(), {}, {}
    for line in body[1:]:
        if line.startswith("- (line "):
            removed.add(int(re.match(r"- \(line (\d+) ", line).group(1)) - 1)
        elif line.startswith("~ "):
            num, text = re.match(r"~ (\d+): (.*)$", line, re.S).groups()
            replaced[int(num) - 1] = text
        elif line.startswith("+ "):
            num, text = re.match(r"\+ (\d+): (.*)$", line, re.S).groups()
            inserted[int(num) - 1] = text
    kept = iter(line for i, line in enumerate(ref_lines) if i not in removed)
    rebuilt = []
    for j in range(total):
        if j in inserted:                 # new line, consumes no reference line
            rebuilt.append(inserted[j])
        elif j in replaced:               # changed line, consumes one reference line
            next(kept)
            rebuilt.append(replaced[j])
        else:
            rebuilt.append(next(kept))
    return rebuilt


def read_file_view(path):
    with open(path, encoding="utf-8", errors="replace") as handle:
        lines = handle.read().splitlines()
    return "\n".join("%d\t%s" % (n, line) for n, line in enumerate(lines, 1))


def main():
    saved = {}
    for dataset in CORPUS:
        root = os.path.join(run.dataset_dir(dataset), "env", "scenarios")
        files = folded = chars_in = chars_out = 0
        for scenario in sorted(os.listdir(root)):
            reuse = content.ContentReuse()
            paths = sorted(os.path.join(b, f) for b, _, fs in os.walk(os.path.join(root, scenario)) for f in fs)
            for path in paths:
                rel = os.path.relpath(path, os.path.join(root, scenario))
                original = read_file_view(path)
                shown = reuse.process("read_file", {"path": rel}, original)
                files += 1
                chars_in += len(original)
                chars_out += len(shown)
                if shown is original:
                    continue
                folded += 1
                if "nothing changed" in shown.split("\n")[0]:
                    continue
                ref_label = re.search(r"identical to (read_file \S+) except", shown).group(1)
                ref = next(r for r in reuse.refs.values() if r[0] == ref_label)
                assert apply_diff(ref[2], shown) == content._lines(original), (dataset, rel)
        print("%-9s files %4d folded %4d  chars %7d -> %7d (%.0f%% saved)  rebuild OK"
              % (dataset, files, folded, chars_in, chars_out, 100 * (1 - chars_out / chars_in)))
        saved[dataset] = 1 - chars_out / chars_in
    out = os.path.join(os.path.dirname(HERE_TESTS), "results", "content_offline.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as handle:  # read by summarize.py
        json.dump(saved, handle, indent=1)


if __name__ == "__main__":
    main()
