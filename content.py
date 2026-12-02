"""Content-level reuse: fold a near-duplicate tool output into an exact diff.

Within one trajectory, every tool output shown to the model in full becomes a
reference. A new output is compared against the references with MinHash (LSH
candidates, then the estimate); for the best few matches an exact line diff is
computed, and if it is small enough the model receives (the old value of a changed
line is in the reference, which the model has already seen verbatim)

    [reuse] read_file inventory/web-03.txt: identical to read_file inventory/web-01.txt
    except these lines (numbers are this output's; 96 lines in total):
    ~ 12: kernel = 5.15.0-105-generic
    + 40: /mnt/backup ...
    - (line 57 of the reference removed) fluent-bit = active

instead of the whole output. The diff is computed by difflib, not estimated, so the
new output is exactly reconstructible from the reference plus the listed lines:
every number, identifier and changed setting survives. MinHash only decides which
reference to diff against; it never decides what is dropped.

The original output is returned unchanged when it is short, when nothing similar
was seen, or when the diff would not save at least MIN_SAVING of the characters.
A folded output never becomes a reference itself, so a reference is always text
the model has seen verbatim.
"""

import difflib
import re
import time

import minhash as mh

MIN_CHARS = 600        # shorter outputs are not worth a reference
SCREEN = 0.5           # estimated Jaccard needed to try a diff
TOP_K = 3              # references diffed per output
MIN_SAVING = 0.3       # fold only if the diff is at most 70% of the original
_NUMBERED = re.compile(r"^(\d+)\t(.*)$")


def _label(tool, args):
    if tool == "read_file":
        return "read_file %s" % args.get("path", "")
    if tool == "grep":
        return "grep %r in %s" % (args.get("regex", ""), args.get("pattern", "*"))
    return "%s %s" % (tool, " ".join(str(v) for v in args.values())[:80])


def _lines(output):
    """Content lines without read_file's `N<TAB>` prefixes (numbers are re-derived)."""
    raw = output.split("\n")
    if raw and all(_NUMBERED.match(line) for line in raw):
        return [_NUMBERED.match(line).group(2) for line in raw]
    return raw


def render_diff(label, ref_label, ref_lines, new_lines):
    """The exact line diff from ref to new, as text the model can apply."""
    out = ["[reuse] %s: identical to %s except these lines "
           "(numbers are this output's; %d lines in total):" % (label, ref_label, len(new_lines))]
    matcher = difflib.SequenceMatcher(None, ref_lines, new_lines, autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            continue
        if op == "replace" and i2 - i1 == j2 - j1:
            for k in range(i2 - i1):
                out.append("~ %d: %s" % (j1 + k + 1, new_lines[j1 + k]))
            continue
        for i in range(i1, i2):
            out.append("- (line %d of the reference removed) %s" % (i + 1, ref_lines[i]))
        for j in range(j1, j2):
            out.append("+ %d: %s" % (j + 1, new_lines[j]))
    return "\n".join(out)


class ContentReuse:
    """Per-trajectory memory of tool outputs the model has seen in full."""

    def __init__(self):
        self.lsh = mh.LSHIndex(bands=32, rows=4)
        self.refs = {}          # ref id -> (label, raw output, content lines)
        self.seconds = 0.0      # overhead spent in process()
        self.calls = self.folded = self.chars_in = self.chars_out = 0
        self.log = []           # every folded output as the model saw it

    def process(self, tool, args, output):
        start = time.perf_counter()
        try:
            result = self._process(tool, args, output)
        finally:
            self.seconds += time.perf_counter() - start
        self.calls += 1
        self.chars_in += len(output)
        self.chars_out += len(result)
        self.folded += result is not output
        return result

    def _process(self, tool, args, output):
        if len(output) < MIN_CHARS or output.startswith(("ERROR", "BLOCKED")):
            return output
        label = _label(tool, args)
        lines = _lines(output)
        sig = mh.signature(mh.shingles("\n".join(lines)))
        best = None
        for estimate, rid in self.lsh.query(sig, SCREEN)[:TOP_K]:
            ref_label, ref_raw, ref_lines = self.refs[rid]
            if ref_raw == output:
                best = "[reuse] %s: identical to %s, shown earlier; nothing changed." % (label, ref_label)
                break
            folded = render_diff(label, ref_label, ref_lines, lines)
            if best is None or len(folded) < len(best):
                best = folded
        if best is not None and len(best) <= (1 - MIN_SAVING) * len(output):
            self.log.append({"label": label, "chars": len(output), "folded": best})
            return best
        rid = len(self.refs)
        self.refs[rid] = (label, output, lines)
        self.lsh.add(rid, sig)
        return output

    def summary(self):
        return {"calls": self.calls, "folded": self.folded, "chars_in": self.chars_in,
                "chars_out": self.chars_out, "seconds": round(self.seconds, 4)}
